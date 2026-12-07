"""Autonomous big-streamer clipper using yt-dlp, FFmpeg hype detection, Whisper, and Ollama."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .analytics_store import AnalyticsStore
from .config import Settings
from .llm_client import LocalLLMClient, LocalLLMError
from .state import ClipCandidate, TranscriptSegment, TransformPlan
from .transcriber import LocalTranscriber
from .tts_engine import LocalTTSEngine
from .video_editor import probe_duration, resolve_ffmpeg_bin


@dataclass
class StreamerVideoCandidate:
    creator: str
    video_id: str
    title: str
    url: str
    duration_sec: float
    attribution: str


def cap_commentary_words(script: str, clip_duration_sec: float, words_per_sec: float = 1.8) -> str:
    """Caps commentary word count so Piper TTS finishes cleanly within clip_duration_sec."""
    max_words = max(16, int(clip_duration_sec * words_per_sec))
    words = " ".join(script.split()).split()
    if len(words) <= max_words:
        return " ".join(words)
    trimmed = " ".join(words[:max_words]).rstrip(",;:")
    if not trimmed.endswith((".", "!", "?")):
        trimmed += "."
    return trimmed


BANNED_AI_CLICHES = (
    "here is why this moment matters",
    "here's why this moment matters",
    "heres why this moment matters",
    "in this clip",
    "let's break this down",
    "lets break this down",
    "follow for more",
    "subscribe for more",
    "like and subscribe",
    "what happens next will",
    "as you can see",
)


def contains_banned_ai_cliche(text: str) -> Optional[str]:
    """Returns matched robotic AI cliché substring if present, else None."""
    normalized = " ".join((text or "").lower().split())
    for phrase in BANNED_AI_CLICHES:
        if phrase in normalized:
            return phrase
    return None


def pace_sandwich_line(text: str, min_words: int, max_words: int, fallback: str) -> str:
    """Enforces compact word-count bounds for sequential intro/outro TTS lines."""
    words = " ".join((text or "").split()).split()
    if len(words) < min_words:
        words = " ".join(fallback.split()).split()
    if len(words) > max_words:
        trimmed = " ".join(words[:max_words]).rstrip(",;:")
        if not trimmed.endswith((".", "!", "?")):
            trimmed += "."
        return trimmed
    out = " ".join(words).rstrip(",;:")
    if out and not out.endswith((".", "!", "?")):
        out += "."
    return out


def sanitize_clipper_line(text: str, min_words: int, max_words: int, fallback: str) -> str:
    """Rejects robotic AI clichés and enforces human-clipper word pacing."""
    cleaned = " ".join((text or "").split())
    if not cleaned or contains_banned_ai_cliche(cleaned):
        cleaned = fallback
    return pace_sandwich_line(cleaned, min_words=min_words, max_words=max_words, fallback=fallback)


def format_top_headline(raw: str, fallback: str = "Unreal Stream Moment", max_chars: int = 32) -> str:
    """Formats a crisp <=32 char Title-Case headline without walls of all-caps."""
    cleaned = " ".join((raw or "").split()).strip(" \"'.,;:|")
    if not cleaned:
        cleaned = fallback
    if len(cleaned) > 4 and cleaned.isupper():
        cleaned = cleaned.title()
    if len(cleaned) <= max_chars:
        return cleaned
    words = cleaned.split()
    kept: List[str] = []
    for w in words:
        candidate = " ".join([*kept, w])
        if len(candidate) <= max_chars:
            kept.append(w)
        else:
            break
    if kept:
        return " ".join(kept)
    return cleaned[:max_chars].rstrip()


def build_clipper_commentary_prompt(
    include_segment_selection: bool = False,
    min_len: int = 15,
    max_len: int = 28,
) -> str:
    """Builds the anti-cliché human-clipper LLM prompt for streamer/clip commentary."""
    intro_part = (
        "You are a viral YouTube Shorts reaction clipper. Select the single funniest or highest-tension "
        f"moment between {int(min_len)} and {int(max_len)} seconds (avoid copyrighted sports broadcasts, "
        "TV/movies, or music videos; prefer gameplay, IRL, or streamer reactions). "
        if include_segment_selection
        else "You are a viral YouTube Shorts reaction clipper. "
    )
    json_fields = (
        "start_sec (float), end_sec (float), hook_title (<= 32 chars), reason (string), "
        "estimated_retention_score (int 0-100), top_headline (<= 32 chars), "
        "intro_hook_speech (string), outro_commentary_speech (string)."
        if include_segment_selection
        else "top_headline (<= 32 chars), intro_hook_speech (string), "
        "outro_commentary_speech (string), contains_synthetic_media (bool)."
    )
    return (
        f"{intro_part}"
        "Write TWO short, natural spoken commentary lines that wrap the clip with zero voiceover during the clip.\n"
        "STRICTLY FORBIDDEN phrases (never use): 'Here is why this moment matters', 'In this clip', "
        "'Let's break this down', 'Follow for more', 'Subscribe for more', 'What happens next will'.\n"
        "Sound like a real human gaming/IRL clipper talking fast to a friend:\n"
        "- intro_hook_speech: 6 to 10 words (~2.2-3.2s), casual spoken hook using natural contractions "
        "(e.g., \"Bro really thought he'd pull this off...\").\n"
        "- outro_commentary_speech: 9 to 14 words (~3.0-4.5s), deadpan reaction or short comment-bait question.\n"
        "- top_headline: <= 32 chars, crisp Title Case hook (NO walls of ALL-CAPS text).\n"
        f"Return JSON: {json_fields}"
    )


def synthesize_sandwich_audio(
    tts: LocalTTSEngine,
    output_dir: Path,
    job_id: str,
    intro_speech: str,
    outro_speech: str,
) -> Tuple[Optional[Path], float, Optional[Path], float]:
    """Synthesizes separate intro.wav and outro.wav Piper files (zero overlap with main clip)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    intro_wav: Optional[Path] = output_dir / f"{job_id}_intro.wav"
    outro_wav: Optional[Path] = output_dir / f"{job_id}_outro.wav"
    intro_dur = 0.0
    outro_dur = 0.0

    try:
        dur = tts.synthesize(intro_speech, intro_wav)
        if dur and dur > 0:
            intro_dur = float(dur)
        else:
            intro_wav = None
    except Exception:
        intro_wav = None

    try:
        dur = tts.synthesize(outro_speech, outro_wav)
        if dur and dur > 0:
            outro_dur = float(dur)
        else:
            outro_wav = None
    except Exception:
        outro_wav = None

    return intro_wav, intro_dur, outro_wav, outro_dur


def load_streamers_config(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Missing streamers watchlist at {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _format_hhmmss(total_seconds: int) -> str:
    secs = max(0, int(total_seconds))
    hh = secs // 3600
    mm = (secs % 3600) // 60
    ss = secs % 60
    return f"{hh:02d}:{mm:02d}:{ss:02d}"


def compute_download_window(
    duration_sec: float,
    slice_sec: int,
    max_full_dur: float,
    video_id: str = "",
    heatmap: Optional[List[Dict[str, Any]]] = None,
) -> Optional[Tuple[int, int]]:
    """Returns (start_sec, end_sec) slice for long VODs, or None to download in full."""
    if 0 < duration_sec <= max_full_dur:
        return None

    # Prefer YouTube 'Most Replayed' heatmap peak when available
    if heatmap:
        valid_points = [
            pt
            for pt in heatmap
            if isinstance(pt, dict)
            and float(pt.get("end_time", 0.0)) > float(pt.get("start_time", 0.0))
        ]
        if valid_points:
            non_intro = [pt for pt in valid_points if float(pt.get("start_time", 0.0)) >= 20.0]
            pool = non_intro if (non_intro and (duration_sec <= 0 or duration_sec > 180)) else valid_points
            peak = max(pool, key=lambda pt: float(pt.get("value", 0.0)))
            mid = 0.5 * (float(peak["start_time"]) + float(peak["end_time"]))
            start = max(0, int(mid - slice_sec / 2.0))
            if duration_sec > 0:
                max_start = max(0, int(duration_sec) - slice_sec)
                start = min(start, max_start)
                end = min(int(duration_sec), start + slice_sec)
            else:
                end = start + slice_sec
            return (start, max(start + 1, end))

    # For long VODs without heatmap (Twitch/Kick/fresh streams), skip the intro screen
    if duration_sec > slice_sec:
        max_start = max(0, int(duration_sec) - slice_sec)
        min_start = min(max_start, max(60, int(duration_sec * 0.12)))
        span = max(0, max_start - min_start)
        digest = int(hashlib.sha256((video_id or "vod").encode("utf-8")).hexdigest()[:8], 16)
        frac = (digest % 500) / 1000.0  # 12%..62% into the VOD
        start = min(max_start, min_start + int(span * frac))
        end = min(int(duration_sec), start + slice_sec)
        return (start, max(start + 1, end))

    return (0, slice_sec)


class StreamerClipFetcher:
    """Monitors streamer channels, downloads bounded slices, and detects hype windows."""

    def __init__(self, settings: Settings, store: AnalyticsStore) -> None:
        self.settings = settings
        self.store = store

    def discover_candidates(
        self,
        streamer_name: str = "",
        runner: Any = subprocess.run,
    ) -> List[StreamerVideoCandidate]:
        cfg = load_streamers_config(self.settings.streamers_path)
        limit = int(cfg.get("playlist_scan_limit", 6))
        max_age_days = int(cfg.get("max_video_age_days", 21))
        cutoff = (datetime.now(timezone.utc) - timedelta(days=max_age_days)).strftime("%Y%m%d")
        watchlist = list(cfg.get("streamers", []))

        if streamer_name.strip():
            needle = streamer_name.strip().lower()
            watchlist = [s for s in watchlist if needle in str(s.get("name", "")).lower()]
            if not watchlist:
                raise ValueError(f"Streamer '{streamer_name}' not found in {self.settings.streamers_path}")
        else:
            # Rotate fairly: least-recently-clipped streamers first (never-clipped first)
            last_seen = self.store.get_creator_last_processed()
            indexed = list(enumerate(watchlist))
            indexed.sort(key=lambda pair: (last_seen.get(str(pair[1].get("name", "Creator")), ""), pair[0]))
            watchlist = [pair[1] for pair in indexed]

        per_streamer: List[List[StreamerVideoCandidate]] = []
        seen_urls: set[str] = set()
        seen_creator_vids: set[Tuple[str, str]] = set()

        for entry in watchlist:
            creator = str(entry.get("name", "Creator"))
            raw_urls = entry.get("channel_urls")
            if isinstance(raw_urls, list) and raw_urls:
                channel_urls = [str(u).strip() for u in raw_urls if str(u).strip()]
            else:
                single = str(entry.get("channel_url", "")).strip()
                channel_urls = [single] if single else []
            attribution = str(
                entry.get("attribution", f"Original stream moment by {creator}")
            )
            if not channel_urls:
                continue

            creator_cands: List[StreamerVideoCandidate] = []
            for channel_url in channel_urls:
                cmd = [
                    sys.executable,
                    "-m",
                    "yt_dlp",
                    "--flat-playlist",
                    "--dump-json",
                    "--no-warnings",
                    "--playlist-end",
                    str(limit),
                    channel_url,
                ]
                try:
                    proc = runner(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=35)
                except Exception:
                    continue
                if proc.returncode != 0:
                    continue
                stdout = proc.stdout.decode("utf-8", errors="replace")
                for line in stdout.splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        item = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    live_status = str(item.get("live_status") or "").lower()
                    if item.get("is_live") or live_status in ("is_live", "is_upcoming", "post_live"):
                        continue
                    vid = str(item.get("id", "")).strip()
                    url = str(item.get("webpage_url") or item.get("url") or "").strip()
                    if vid and not url.startswith("http"):
                        url = f"https://www.youtube.com/watch?v={vid}"
                    if not url or url in seen_urls or self.store.is_source_processed(url):
                        continue
                    if vid and (creator, vid) in seen_creator_vids:
                        continue
                    upload_date = str(item.get("upload_date", "") or "")
                    if upload_date and len(upload_date) == 8 and upload_date < cutoff:
                        continue
                    dur = float(item.get("duration") or 0.0)
                    if 0 < dur < 22.0:
                        continue
                    seen_urls.add(url)
                    if vid:
                        seen_creator_vids.add((creator, vid))
                    creator_cands.append(
                        StreamerVideoCandidate(
                            creator=creator,
                            video_id=vid or "clip",
                            title=str(item.get("title", creator)).strip(),
                            url=url,
                            duration_sec=dur,
                            attribution=attribution,
                        )
                    )
                if len(creator_cands) >= 2:
                    break

            if creator_cands:
                per_streamer.append(creator_cands)

        # Round-robin interleave across streamers so one creator never monopolizes runs
        interleaved: List[StreamerVideoCandidate] = []
        max_len = max((len(c) for c in per_streamer), default=0)
        for idx in range(max_len):
            for group in per_streamer:
                if idx < len(group):
                    interleaved.append(group[idx])
        return interleaved

    def inspect_candidate_metadata(
        self,
        candidate: StreamerVideoCandidate,
        runner: Any = subprocess.run,
    ) -> Dict[str, Any]:
        """Fetches full video JSON (heatmap, upload_date, live_status, duration) without downloading."""
        cfg = load_streamers_config(self.settings.streamers_path)
        max_age_days = int(cfg.get("max_video_age_days", 21))
        cutoff = (datetime.now(timezone.utc) - timedelta(days=max_age_days)).strftime("%Y%m%d")

        cmd = [
            sys.executable,
            "-m",
            "yt_dlp",
            "--dump-single-json",
            "--skip-download",
            "--no-warnings",
        ]
        if shutil.which("node"):
            cmd.extend(["--js-runtimes", "node"])
        cmd.append(candidate.url)

        proc = runner(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=35)
        if proc.returncode != 0:
            err_tail = proc.stderr.decode("utf-8", errors="replace")[-300:]
            raise RuntimeError(f"Metadata check failed for {candidate.url}: {err_tail}")

        data = json.loads(proc.stdout.decode("utf-8", errors="replace") or "{}")
        live_status = str(data.get("live_status") or "").lower()
        if data.get("is_live") or live_status in ("is_live", "is_upcoming", "post_live"):
            raise RuntimeError(f"Skipping active/upcoming stream ({live_status}): {candidate.url}")

        upload_date = str(data.get("upload_date", "") or "")
        if upload_date and len(upload_date) == 8 and upload_date < cutoff:
            raise RuntimeError(f"Skipping old VOD ({upload_date} < {cutoff}): {candidate.url}")

        dur = float(data.get("duration") or 0.0)
        if dur > 0:
            candidate.duration_sec = dur
        return data

    def _ensure_ytdlp_ffmpeg_dir(self) -> Path:
        ff = Path(resolve_ffmpeg_bin(self.settings.ffmpeg_bin))
        if ff.name.lower() in ("ffmpeg.exe", "ffmpeg"):
            return ff.parent
        shim_dir = Path("tools/ffmpeg")
        shim_dir.mkdir(parents=True, exist_ok=True)
        shim_exe = shim_dir / ("ffmpeg.exe" if ff.suffix.lower() == ".exe" else "ffmpeg")
        if not shim_exe.exists() or shim_exe.stat().st_size != ff.stat().st_size:
            shutil.copy2(ff, shim_exe)
        return shim_dir

    def _cleanup_part_files(self, prefix: str) -> None:
        if not self.settings.streamers_input_dir.exists():
            return
        for p in self.settings.streamers_input_dir.glob(f"{prefix}*"):
            if p.name.endswith((".part", ".ytdl")) or ".part-" in p.name:
                try:
                    p.unlink()
                except OSError:
                    pass

    def download_bounded_clip(
        self,
        candidate: StreamerVideoCandidate,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Path:
        cfg = load_streamers_config(self.settings.streamers_path)
        max_full_dur = float(cfg.get("max_download_duration_sec", 360))
        slice_sec = int(cfg.get("slice_duration_sec", 240))
        ffmpeg_dir = self._ensure_ytdlp_ffmpeg_dir()

        self.settings.streamers_input_dir.mkdir(parents=True, exist_ok=True)
        slug = re.sub(r"[^a-z0-9]+", "_", candidate.creator.lower()).strip("_")
        file_prefix = f"{slug}_{candidate.video_id}"
        self._cleanup_part_files(file_prefix)

        out_template = self.settings.streamers_input_dir / f"{file_prefix}.%(ext)s"
        expected_mp4 = self.settings.streamers_input_dir / f"{file_prefix}.mp4"

        cmd = [
            sys.executable,
            "-m",
            "yt_dlp",
            "--no-playlist",
            "--ffmpeg-location",
            str(ffmpeg_dir),
            "-f",
            "bv*[height<=1080][ext=mp4]+ba[ext=m4a]/b[height<=1080][ext=mp4]/b[height<=1080]/b",
            "--merge-output-format",
            "mp4",
            "-o",
            str(out_template),
        ]
        if shutil.which("node"):
            cmd.extend(["--js-runtimes", "node"])

        heatmap = metadata.get("heatmap") if isinstance(metadata, dict) else None
        window = compute_download_window(
            duration_sec=candidate.duration_sec,
            slice_sec=slice_sec,
            max_full_dur=max_full_dur,
            video_id=candidate.video_id,
            heatmap=heatmap,
        )
        if window is not None:
            start_s, end_s = window
            cmd.extend(["--download-sections", f"*{_format_hhmmss(start_s)}-{_format_hhmmss(end_s)}"])
        cmd.append(candidate.url)

        try:
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=300)
        except subprocess.TimeoutExpired as exc:
            self._cleanup_part_files(file_prefix)
            raise RuntimeError(f"yt-dlp download timed out for {candidate.url}") from exc

        if proc.returncode != 0 or not expected_mp4.exists():
            self._cleanup_part_files(file_prefix)
            err_tail = proc.stderr.decode("utf-8", errors="replace")[-600:]
            raise RuntimeError(f"yt-dlp download failed for {candidate.url}:\n{err_tail}")
        return expected_mp4

    def detect_audio_hype_windows(
        self,
        media_path: Path,
        total_duration: float,
        top_k: int = 3,
    ) -> List[Tuple[float, float]]:
        """Scans audio RMS energy via FFmpeg astats and returns top-k hype (timestamp, rms_db)."""
        ff = resolve_ffmpeg_bin(self.settings.ffmpeg_bin)
        cmd = [
            ff,
            "-hide_banner",
            "-i",
            str(media_path),
            "-vn",
            "-af",
            "astats=metadata=1:reset=45,ametadata=print:key=lavfi.astats.Overall.RMS_level",
            "-f",
            "null",
            "-",
        ]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
        stderr = proc.stderr.decode("utf-8", errors="replace")

        samples: List[Tuple[float, float]] = []
        current_pts: Optional[float] = None
        for line in stderr.splitlines():
            m_pts = re.search(r"pts_time:(\d+(?:\.\d+)?)", line)
            if m_pts:
                current_pts = float(m_pts.group(1))
                continue
            m_rms = re.search(r"RMS_level=(-?\d+(?:\.\d+)?)", line)
            if m_rms and current_pts is not None:
                rms_val = float(m_rms.group(1))
                if rms_val > -80.0:
                    samples.append((current_pts, rms_val))

        if not samples:
            step = max(10.0, total_duration / float(top_k + 1))
            return [(round(step * i, 1), -20.0) for i in range(1, top_k + 1)]

        # Bucket into 10-second windows so spikes aren't all adjacent frames
        buckets: Dict[int, Tuple[float, float]] = {}
        for ts, rms in samples:
            b = int(ts // 10)
            if b not in buckets or rms > buckets[b][1]:
                buckets[b] = (round(ts, 1), rms)

        ranked = sorted(buckets.values(), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]

    def plan_streamer_clip(
        self,
        media_path: Path,
        creator_name: str,
        attribution: str,
        transcript: List[TranscriptSegment],
        total_duration: float,
        llm: LocalLLMClient,
        tts: LocalTTSEngine,
        job_id: str,
        retention_guidance: str = "",
    ) -> Tuple[ClipCandidate, TransformPlan]:
        hype_peaks = self.detect_audio_hype_windows(media_path, total_duration=total_duration)
        peak_summary = ", ".join(f"{ts:.1f}s (RMS {rms:.1f} dB)" for ts, rms in hype_peaks)

        transcript_excerpt = "\n".join(
            f"[{s.start:.1f}-{s.end:.1f}] {s.text}" for s in transcript[:140]
        )
        max_len = min(28.0, total_duration)
        min_len = min(15.0, max_len)

        system_prompt = build_clipper_commentary_prompt(
            include_segment_selection=True,
            min_len=int(min_len),
            max_len=int(max_len),
        )
        user_prompt = (
            f"Creator: {creator_name}\n"
            f"Total clip duration: {total_duration:.1f}s\n"
            f"Top audio-energy hype timestamps: {peak_summary}\n"
            f"Channel retention guidance: {retention_guidance}\n"
            f"Transcript:\n{transcript_excerpt[:2400]}"
        )

        fallback_intro = f"Bro really didn't see what {creator_name} was about to do."
        fallback_outro = (
            f"Chat wasn't ready for {creator_name} to pull that off. Was that pure luck?"
        )

        try:
            data = llm.chat_json(system_prompt, user_prompt, temperature=0.5)
            anchor = hype_peaks[0][0] if hype_peaks else 0.0
            start_s = max(0.0, float(data.get("start_sec", max(0.0, anchor - 8.0))))
            end_s = min(total_duration, float(data.get("end_sec", start_s + max_len)))
            if end_s - start_s < min_len or end_s - start_s > max_len:
                end_s = min(total_duration, start_s + max_len)
                if end_s - start_s < min_len and total_duration >= min_len:
                    start_s = max(0.0, end_s - min_len)
            hook_title = format_top_headline(
                str(data.get("hook_title", "")),
                fallback=f"{creator_name} Wild Moment",
                max_chars=32,
            )
            top_headline = format_top_headline(
                str(data.get("top_headline") or data.get("intro_hook_text") or hook_title),
                fallback=hook_title,
                max_chars=32,
            )
            raw_intro = str(data.get("intro_hook_speech", "")).strip()
            raw_outro = str(
                data.get("outro_commentary_speech") or data.get("outro_takeaway") or ""
            ).strip()
            reason = str(data.get("reason", "Audio hype spike + high comedic tension"))
            est_ret = int(data.get("estimated_retention_score", 85))
        except LocalLLMError:
            anchor = hype_peaks[0][0] if hype_peaks else 0.0
            start_s = max(0.0, min(max(0.0, total_duration - max_len), anchor - 6.0))
            end_s = min(total_duration, start_s + max_len)
            hook_title = format_top_headline(f"{creator_name} Chaos Moment", max_chars=32)
            top_headline = hook_title
            raw_intro = fallback_intro
            raw_outro = fallback_outro
            reason = "Fallback around peak audio RMS spike"
            est_ret = 78

        intro_speech = sanitize_clipper_line(
            raw_intro, min_words=6, max_words=10, fallback=fallback_intro
        )
        outro_speech = sanitize_clipper_line(
            raw_outro, min_words=9, max_words=14, fallback=fallback_outro
        )

        intro_wav, intro_dur, outro_wav, outro_dur = synthesize_sandwich_audio(
            tts=tts,
            output_dir=self.settings.output_dir,
            job_id=job_id,
            intro_speech=intro_speech,
            outro_speech=outro_speech,
        )

        # Keep main clip duration balanced so snappy Edge TTS still clears transformative_ratio
        comm_dur = intro_dur + outro_dur
        if comm_dur > 0 and self.settings.min_clip_commentary_ratio > 0:
            max_allowed_main = (comm_dur / self.settings.min_clip_commentary_ratio) - comm_dur - 0.6
            if max_allowed_main >= 12.0 and (end_s - start_s) > max_allowed_main:
                end_s = min(total_duration, start_s + max_allowed_main)

        candidate = ClipCandidate(
            start_sec=round(start_s, 2),
            end_sec=round(end_s, 2),
            hook_title=hook_title,
            reason=reason,
            estimated_retention_score=est_ret,
        )
        plan = TransformPlan(
            intro_hook_text=top_headline,
            commentary_script=f"{intro_speech} {outro_speech}".strip(),
            outro_takeaway=outro_speech,
            source_attribution=attribution,
            contains_synthetic_media=self.settings.default_contains_synthetic_media,
            commentary_audio_path=intro_wav,
            commentary_duration_sec=round(intro_dur + outro_dur, 3),
            intro_hook_speech=intro_speech,
            outro_commentary_speech=outro_speech,
            intro_audio_path=intro_wav,
            intro_duration_sec=round(intro_dur, 3),
            outro_audio_path=outro_wav,
            outro_duration_sec=round(outro_dur, 3),
            main_clip_duration_sec=round(max(1.0, end_s - start_s), 3),
        )
        return candidate, plan
