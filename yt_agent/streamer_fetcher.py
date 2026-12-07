"""Autonomous big-streamer clipper using yt-dlp, FFmpeg hype detection, Whisper, and Ollama."""

from __future__ import annotations

import hashlib
import json
import logging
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
from .video_editor import detect_leading_silence, probe_duration, resolve_ffmpeg_bin

logger = logging.getLogger(__name__)


@dataclass
class StreamerVideoCandidate:
    creator: str
    video_id: str
    title: str
    url: str
    duration_sec: float
    attribution: str
    upload_age_hours: Optional[float] = None
    published_timestamp: Optional[float] = None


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
    "here is why",
    "here's why",
    "heres why",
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
    if re.search(r"\bsubscribe\b", normalized):
        return "subscribe"
    return None


def pace_sandwich_line(
    text: str,
    min_words: int,
    max_words: int,
    fallback: str,
    require_question: bool = False,
) -> str:
    """Enforces compact word-count bounds (and optional '?' ending) for intro/outro TTS lines."""
    cleaned = " ".join((text or "").split())
    words = cleaned.split()

    if require_question:
        if not cleaned.endswith("?"):
            words = " ".join(fallback.split()).split()
        elif len(words) > max_words:
            # Try keeping the final question sentence intact if it fits bounds
            sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if s.strip()]
            q_sent = sentences[-1] if sentences and sentences[-1].endswith("?") else ""
            q_words = q_sent.split()
            if min_words <= len(q_words) <= max_words:
                words = q_words
            else:
                words = " ".join(fallback.split()).split()
        elif len(words) < min_words:
            words = " ".join(fallback.split()).split()

        if len(words) > max_words:
            words = " ".join(fallback.split()).split()[:max_words]
        out = " ".join(words).rstrip(",;:.")
        if out and not out.endswith("?"):
            out += "?"
        return out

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


def sanitize_clipper_line(
    text: str,
    min_words: int,
    max_words: int,
    fallback: str,
    require_question: bool = False,
) -> str:
    """Rejects robotic AI clichés and enforces human-clipper word pacing."""
    cleaned = " ".join((text or "").split())
    if not cleaned or contains_banned_ai_cliche(cleaned):
        cleaned = fallback
    return pace_sandwich_line(
        cleaned,
        min_words=min_words,
        max_words=max_words,
        fallback=fallback,
        require_question=require_question,
    )


def format_top_headline(
    raw: str,
    fallback: str = "Wait Until You See This",
    max_chars: int = 30,
    max_words: int = 6,
) -> str:
    """Formats a crisp 4-6 word (<=30 char) Title-Case open-loop headline without all-caps."""
    cleaned = re.sub(r"[\u3000-\u9fff\uf900-\ufaff]+", " ", raw or "")
    cleaned = " ".join(cleaned.split()).strip(" \"'.,;:|")
    if not cleaned:
        cleaned = fallback
    if len(cleaned) > 4 and cleaned.isupper():
        cleaned = cleaned.title()
    words = cleaned.split()
    if max_words > 0 and len(words) > max_words:
        cleaned = " ".join(words[:max_words])
    if len(cleaned) <= max_chars:
        return cleaned
    kept: List[str] = []
    for w in cleaned.split():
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
    min_len: int = 14,
    max_len: int = 24,
) -> str:
    """Builds the anti-cliché human-clipper LLM prompt for streamer/clip commentary."""
    intro_part = (
        "You are a viral YouTube Shorts reaction clipper. Select the single funniest or highest-tension "
        f"self-contained peak moment between {int(min_len)} and {int(max_len)} seconds, centered tightly "
        "around the loudest or funniest payoff rather than a long build-up "
        "(avoid copyrighted sports broadcasts, TV/movies, or music videos; prefer gameplay, IRL, or streamer reactions). "
        if include_segment_selection
        else "You are a viral YouTube Shorts reaction clipper. "
    )
    json_fields = (
        "start_sec (float), end_sec (float), hook_title (<= 30 chars), reason (string), "
        "estimated_retention_score (int 0-100), top_headline (<= 30 chars), "
        "intro_hook_speech (string), outro_commentary_speech (string)."
        if include_segment_selection
        else "top_headline (<= 30 chars), intro_hook_speech (string), "
        "outro_commentary_speech (string), contains_synthetic_media (bool)."
    )
    return (
        f"{intro_part}"
        "Write TWO short, natural spoken commentary lines in English that wrap the clip with zero voiceover during the clip.\n"
        "STRICTLY FORBIDDEN words/phrases (never use): 'Subscribe', 'Follow for more', 'Here is why', "
        "'In this clip', 'Let's break this down', 'What happens next will'.\n"
        "Use ONLY natural English (ASCII/Latin text, never Chinese or other languages). "
        "Sound like a real human gaming/IRL clipper talking fast to a friend:\n"
        "- top_headline: 4 to 6 punchy open-loop words (<= 30 chars) in Title Case that tease the payoff "
        "without spoiling it (NO ALL-CAPS).\n"
        "- intro_hook_speech: 6 to 9 spoken words (~2.2-2.8s), casual spoken hook using natural contractions "
        "(e.g., \"Bro really thought he'd pull this off...\").\n"
        "- outro_commentary_speech: 8 to 12 spoken words (~3.0-3.8s) that MUST end with a short, "
        "opinion-splitting debate question ending in '?' (e.g., \"Was that fair or way too far?\") "
        "to spark comments while the Short loops.\n"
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


def resolve_freshness_limits(cfg: Dict[str, Any]) -> Tuple[float, float]:
    """Returns (preferred_fresh_hours, max_age_hours) with 12h/72h defaults."""
    preferred_fresh_hours = float(cfg.get("preferred_fresh_hours", 12))
    if "max_age_hours" in cfg:
        max_age_hours = float(cfg["max_age_hours"])
    elif "max_video_age_days" in cfg:
        max_age_hours = float(cfg["max_video_age_days"]) * 24.0
    else:
        max_age_hours = 72.0
    return max(1.0, preferred_fresh_hours), max(1.0, max_age_hours)


def extract_upload_age_hours(
    item: Dict[str, Any],
    now_utc: Optional[datetime] = None,
) -> Optional[float]:
    """Computes video age in hours from yt-dlp timestamp/release_timestamp or upload_date."""
    now = now_utc or datetime.now(timezone.utc)
    now_ts = now.timestamp()
    for key in ("release_timestamp", "timestamp"):
        raw_ts = item.get(key)
        if raw_ts is not None and raw_ts != "":
            try:
                ts_val = float(raw_ts)
                if ts_val > 0:
                    return round(max(0.0, (now_ts - ts_val) / 3600.0), 2)
            except (TypeError, ValueError):
                pass

    upload_date = str(item.get("upload_date") or "").strip()
    if len(upload_date) == 8 and upload_date.isdigit():
        try:
            dt_mid = datetime.strptime(upload_date, "%Y%m%d").replace(
                hour=12, tzinfo=timezone.utc
            )
            return round(max(0.0, (now - dt_mid).total_seconds() / 3600.0), 2)
        except ValueError:
            return None
    return None


def freshness_tier(age_hours: Optional[float], preferred_fresh_hours: float = 12.0) -> int:
    """Ranks uploads: 0 (<12h), 1 (<48h), 2 (<max_age), 3 (unknown timestamp)."""
    if age_hours is None:
        return 3
    if age_hours <= preferred_fresh_hours:
        return 0
    if age_hours <= 48.0:
        return 1
    return 2


def clamp_hype_segment(
    start_sec: float,
    end_sec: float,
    total_duration: float,
    anchor_sec: float = 0.0,
    target_min: float = 14.0,
    target_max: float = 24.0,
    hard_min: float = 12.0,
    hard_max: float = 25.0,
) -> Tuple[float, float]:
    """Clamps segment to [hard_min, hard_max] (target 14-24s) centered around anchor_sec."""
    if total_duration <= 0:
        return (0.0, 0.0)
    if total_duration <= hard_min:
        s = max(0.0, min(start_sec, max(0.0, total_duration - 1.0)))
        e = min(total_duration, end_sec)
        if e - s < min(1.0, total_duration):
            return (0.0, round(total_duration, 2))
        return (round(s, 2), round(e, 2))

    eff_max = min(hard_max, total_duration)
    eff_target_max = min(target_max, eff_max)
    eff_target_min = min(target_min, eff_target_max)

    s = max(0.0, min(start_sec, total_duration - hard_min))
    e = min(total_duration, max(s + 0.1, end_sec))
    dur = e - s

    if dur > eff_max:
        if s <= anchor_sec <= e:
            s = max(s, anchor_sec - eff_target_max * 0.5)
            e = min(total_duration, s + eff_target_max)
            if e - s < eff_target_max:
                s = max(0.0, e - eff_target_max)
        else:
            e = min(total_duration, s + eff_target_max)
    elif dur < hard_min:
        e = min(total_duration, s + eff_target_min)
        if e - s < hard_min:
            s = max(0.0, e - hard_min)

    return (round(s, 2), round(e, 2))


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
        now_utc: Optional[datetime] = None,
    ) -> List[StreamerVideoCandidate]:
        cfg = load_streamers_config(self.settings.streamers_path)
        limit = int(cfg.get("playlist_scan_limit", 6))
        preferred_fresh_hours, max_age_hours = resolve_freshness_limits(cfg)
        now = now_utc or datetime.now(timezone.utc)
        cutoff = (now - timedelta(hours=max_age_hours)).strftime("%Y%m%d")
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
        streamer_order: Dict[str, int] = {}
        seen_urls: set[str] = set()
        seen_creator_vids: set[Tuple[str, str]] = set()

        for s_idx, entry in enumerate(watchlist):
            creator = str(entry.get("name", "Creator"))
            streamer_order.setdefault(creator, s_idx)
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
                ]
                if "youtube.com" in channel_url.lower() or "youtu.be" in channel_url.lower():
                    cmd.extend(["--extractor-args", "youtubetab:approximate_date"])
                cmd.append(channel_url)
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

                    age_hours = extract_upload_age_hours(item, now_utc=now)
                    if age_hours is not None and age_hours > max_age_hours:
                        continue
                    upload_date = str(item.get("upload_date", "") or "")
                    if age_hours is None and upload_date and len(upload_date) == 8 and upload_date < cutoff:
                        continue

                    dur = float(item.get("duration") or 0.0)
                    if 0 < dur < 22.0:
                        continue

                    raw_ts = item.get("release_timestamp") or item.get("timestamp")
                    pub_ts = float(raw_ts) if raw_ts not in (None, "") else None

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
                            upload_age_hours=age_hours,
                            published_timestamp=pub_ts,
                        )
                    )
                fresh_count = sum(
                    1
                    for c in creator_cands
                    if c.upload_age_hours is not None and c.upload_age_hours <= preferred_fresh_hours
                )
                if fresh_count >= 2:
                    break

            if creator_cands:
                creator_cands.sort(
                    key=lambda c: (
                        freshness_tier(c.upload_age_hours, preferred_fresh_hours),
                        c.upload_age_hours if c.upload_age_hours is not None else 1e9,
                    )
                )
                per_streamer.append(creator_cands)

        # Rank known-timestamp uploads strictly by freshness tier (<12h first, newest first,
        # then <48h, then <max_age_hours), followed by round-robin unknown-timestamp items.
        known_dated: List[StreamerVideoCandidate] = []
        unknown_groups: List[List[StreamerVideoCandidate]] = []
        for group in per_streamer:
            unk: List[StreamerVideoCandidate] = []
            for cand in group:
                if cand.upload_age_hours is not None:
                    known_dated.append(cand)
                else:
                    unk.append(cand)
            if unk:
                unknown_groups.append(unk)

        known_dated.sort(
            key=lambda c: (
                freshness_tier(c.upload_age_hours, preferred_fresh_hours),
                c.upload_age_hours if c.upload_age_hours is not None else 1e9,
                streamer_order.get(c.creator, 999),
            )
        )

        interleaved_unknown: List[StreamerVideoCandidate] = []
        max_len = max((len(g) for g in unknown_groups), default=0)
        for idx in range(max_len):
            for group in unknown_groups:
                if idx < len(group):
                    interleaved_unknown.append(group[idx])

        return [*known_dated, *interleaved_unknown]

    def inspect_candidate_metadata(
        self,
        candidate: StreamerVideoCandidate,
        runner: Any = subprocess.run,
        now_utc: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """Fetches full video JSON (heatmap, upload timestamp/date, live_status, duration) without downloading."""
        cfg = load_streamers_config(self.settings.streamers_path)
        _pref_fresh, max_age_hours = resolve_freshness_limits(cfg)
        now = now_utc or datetime.now(timezone.utc)
        cutoff = (now - timedelta(hours=max_age_hours)).strftime("%Y%m%d")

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

        age_hours = extract_upload_age_hours(data, now_utc=now)
        if age_hours is not None:
            candidate.upload_age_hours = age_hours
        raw_ts = data.get("release_timestamp") or data.get("timestamp")
        if raw_ts not in (None, ""):
            try:
                candidate.published_timestamp = float(raw_ts)
            except (TypeError, ValueError):
                pass

        if age_hours is not None and age_hours > max_age_hours:
            raise RuntimeError(
                f"Skipping old VOD ({age_hours:.1f}h > {max_age_hours:.0f}h): {candidate.url}"
            )
        upload_date = str(data.get("upload_date", "") or "")
        if age_hours is None and upload_date and len(upload_date) == 8 and upload_date < cutoff:
            raise RuntimeError(f"Skipping old VOD ({upload_date} < {cutoff}): {candidate.url}")

        dur = float(data.get("duration") or 0.0)
        if dur > 0:
            candidate.duration_sec = dur
        age_str = f"{candidate.upload_age_hours:.1f}h" if candidate.upload_age_hours is not None else "unknown"
        logger.info("Inspected %s candidate '%s' (age=%s)", candidate.creator, candidate.title, age_str)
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
        max_len = min(24.0, total_duration)
        min_len = min(14.0, max_len)

        system_prompt = build_clipper_commentary_prompt(
            include_segment_selection=True,
            min_len=int(round(min_len)),
            max_len=int(round(max_len)),
        )
        user_prompt = (
            f"Creator: {creator_name}\n"
            f"Total clip duration: {total_duration:.1f}s\n"
            f"Top audio-energy hype timestamps: {peak_summary}\n"
            f"Channel retention guidance: {retention_guidance}\n"
            f"Transcript:\n{transcript_excerpt[:2400]}"
        )

        fallback_intro = f"Bro really didn't see what {creator_name} was doing."
        if len(fallback_intro.split()) > 9:
            fallback_intro = "Bro really didn't see what was coming next."
        fallback_outro = "Chat actually lost it. Was that fair or way too far?"

        anchor = hype_peaks[0][0] if hype_peaks else 0.0
        try:
            data = llm.chat_json(system_prompt, user_prompt, temperature=0.5)
            raw_start = max(0.0, float(data.get("start_sec", max(0.0, anchor - 8.0))))
            raw_end = min(total_duration, float(data.get("end_sec", raw_start + max_len)))
            start_s, end_s = clamp_hype_segment(
                start_sec=raw_start,
                end_sec=raw_end,
                total_duration=total_duration,
                anchor_sec=anchor,
                target_min=14.0,
                target_max=24.0,
                hard_min=12.0,
                hard_max=25.0,
            )
            hook_title = format_top_headline(
                str(data.get("hook_title", "")),
                fallback=f"Wait Until {creator_name} Reacts",
                max_chars=30,
                max_words=6,
            )
            top_headline = format_top_headline(
                str(data.get("top_headline") or data.get("intro_hook_text") or hook_title),
                fallback=hook_title,
                max_chars=30,
                max_words=6,
            )
            raw_intro = str(data.get("intro_hook_speech", "")).strip()
            raw_outro = str(
                data.get("outro_commentary_speech") or data.get("outro_takeaway") or ""
            ).strip()
            reason = str(data.get("reason", "Audio hype spike + high comedic tension"))
            est_ret = int(data.get("estimated_retention_score", 85))
        except LocalLLMError:
            raw_start = max(0.0, min(max(0.0, total_duration - max_len), anchor - 7.0))
            raw_end = min(total_duration, raw_start + max_len)
            start_s, end_s = clamp_hype_segment(
                start_sec=raw_start,
                end_sec=raw_end,
                total_duration=total_duration,
                anchor_sec=anchor,
                target_min=14.0,
                target_max=24.0,
                hard_min=12.0,
                hard_max=25.0,
            )
            hook_title = format_top_headline(
                f"Wait Until {creator_name} Reacts", max_chars=30, max_words=6
            )
            top_headline = hook_title
            raw_intro = fallback_intro
            raw_outro = fallback_outro
            reason = "Fallback around peak audio RMS spike"
            est_ret = 78

        # Trim leading silence (> 0.35s) at start of selected main clip so reaction hits immediately
        trim_offset = detect_leading_silence(
            media_path,
            start_sec=start_s,
            duration_sec=max(0.0, end_s - start_s),
            ffmpeg_bin=self.settings.ffmpeg_bin,
        )
        if trim_offset > 0.0:
            desired_len = end_s - start_s
            new_start = min(total_duration - min(12.0, desired_len), start_s + trim_offset)
            if new_start > start_s:
                start_s = round(new_start, 2)
                end_s = round(min(total_duration, start_s + desired_len), 2)
                start_s, end_s = clamp_hype_segment(
                    start_sec=start_s,
                    end_sec=end_s,
                    total_duration=total_duration,
                    anchor_sec=anchor,
                    target_min=14.0,
                    target_max=24.0,
                    hard_min=12.0,
                    hard_max=25.0,
                )

        intro_speech = sanitize_clipper_line(
            raw_intro, min_words=6, max_words=9, fallback=fallback_intro
        )
        outro_speech = sanitize_clipper_line(
            raw_outro,
            min_words=8,
            max_words=12,
            fallback=fallback_outro,
            require_question=True,
        )

        intro_wav, intro_dur, outro_wav, outro_dur = synthesize_sandwich_audio(
            tts=tts,
            output_dir=self.settings.output_dir,
            job_id=job_id,
            intro_speech=intro_speech,
            outro_speech=outro_speech,
        )

        # Keep main clip balanced within 18-32s total rendered Short & >= min_clip_commentary_ratio
        comm_dur = intro_dur + outro_dur
        intro_seg_est = (intro_dur + 0.2) if intro_dur > 0 else 2.5
        outro_seg_est = (outro_dur + 0.3) if outro_dur > 0 else 3.5

        min_for_18s = max(12.0, 18.0 - intro_seg_est - outro_seg_est)
        if total_duration >= min_for_18s and (end_s - start_s) < min_for_18s:
            target_len = min(24.0, max(14.0, min_for_18s))
            end_s = min(total_duration, start_s + target_len)
            if end_s - start_s < min_for_18s:
                start_s = max(0.0, end_s - min_for_18s)
            start_s = round(start_s, 2)
            end_s = round(end_s, 2)

        max_for_32s = 32.0 - intro_seg_est - outro_seg_est
        if max_for_32s >= 12.0 and (end_s - start_s) > max_for_32s:
            end_s = round(min(total_duration, start_s + max_for_32s), 2)

        if comm_dur > 0 and self.settings.min_clip_commentary_ratio > 0:
            max_allowed_main = (comm_dur / self.settings.min_clip_commentary_ratio) - comm_dur - 0.6
            if max_allowed_main >= min_for_18s and (end_s - start_s) > max_allowed_main:
                end_s = round(min(total_duration, start_s + max_allowed_main), 2)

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
