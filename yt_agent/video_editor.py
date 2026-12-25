"""FFmpeg 9:16 YouTube Shorts renderer with ASS captions, NVENC/x264, and audio mixing."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import List, Optional, Tuple

from .state import TranscriptSegment, WordStamp


@dataclass
class SandwichRenderResult:
    total_duration_sec: float
    intro_duration_sec: float
    main_duration_sec: float
    outro_duration_sec: float


@lru_cache(maxsize=8)
def _is_runnable_binary(binary: str, min_avutil_major: int = 56) -> bool:
    """Verifies a binary launches and is modern enough (skips 2013 Panda3D stubs)."""
    try:
        proc = subprocess.run(
            [binary, "-version"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        if proc.returncode != 0:
            return False
        text = proc.stdout.decode("utf-8", errors="replace")
        match = re.search(r"libavutil\s+(\d+)\.", text)
        if match and int(match.group(1)) < min_avutil_major:
            return False
        return True
    except OSError:
        return False


def resolve_ffmpeg_bin(preferred: str = "") -> str:
    """Returns a working ffmpeg executable path (explicit -> PATH -> imageio-ffmpeg)."""
    candidates: List[str] = []
    if preferred.strip():
        candidates.append(preferred.strip())
    which_ff = shutil.which("ffmpeg")
    if which_ff:
        candidates.append(which_ff)
    try:
        import imageio_ffmpeg

        bundled = imageio_ffmpeg.get_ffmpeg_exe()
        if bundled:
            candidates.append(bundled)
    except Exception:
        pass

    for cand in candidates:
        if _is_runnable_binary(cand):
            return cand
    raise RuntimeError(
        "No working ffmpeg executable found. Install FFmpeg or `pip install imageio-ffmpeg`."
    )


def resolve_ffprobe_bin(preferred: str = "") -> Optional[str]:
    """Returns a working ffprobe executable path if available, else None."""
    candidates: List[str] = []
    if preferred.strip():
        candidates.append(preferred.strip())
    which_fp = shutil.which("ffprobe")
    if which_fp:
        candidates.append(which_fp)
    for cand in candidates:
        if _is_runnable_binary(cand):
            return cand
    return None


def _inspect_with_ffmpeg(media_path: Path, ffmpeg_bin: str) -> str:
    proc = subprocess.run(
        [ffmpeg_bin, "-hide_banner", "-i", str(media_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    return proc.stderr.decode("utf-8", errors="replace")


def probe_duration(
    media_path: Path,
    ffprobe_bin: Optional[str] = None,
    ffmpeg_bin: Optional[str] = None,
) -> float:
    """Returns media duration in seconds via ffprobe or ffmpeg stderr fallback."""
    fp = resolve_ffprobe_bin(ffprobe_bin or "")
    if fp:
        cmd = [
            fp,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "json",
            str(media_path),
        ]
        out = subprocess.check_output(cmd, stderr=subprocess.PIPE).decode("utf-8")
        data = json.loads(out)
        return float(data["format"]["duration"])

    ff = resolve_ffmpeg_bin(ffmpeg_bin or "")
    info = _inspect_with_ffmpeg(media_path, ff)
    match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", info)
    if not match:
        raise RuntimeError(f"Could not determine duration for {media_path}")
    hrs, mins, secs = int(match.group(1)), int(match.group(2)), float(match.group(3))
    return hrs * 3600.0 + mins * 60.0 + secs


def probe_video_dimensions(
    video_path: Path,
    ffprobe_bin: Optional[str] = None,
    ffmpeg_bin: Optional[str] = None,
) -> Tuple[int, int]:
    """Returns (width, height) of the primary video stream."""
    fp = resolve_ffprobe_bin(ffprobe_bin or "")
    if fp:
        out = subprocess.check_output(
            [
                fp,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height",
                "-of",
                "json",
                str(video_path),
            ],
            stderr=subprocess.PIPE,
        ).decode("utf-8")
        stream = json.loads(out)["streams"][0]
        return int(stream["width"]), int(stream["height"])

    ff = resolve_ffmpeg_bin(ffmpeg_bin or "")
    info = _inspect_with_ffmpeg(video_path, ff)
    for line in info.splitlines():
        if "Video:" in line:
            match = re.search(r",\s*(\d{2,5})x(\d{2,5})(?:[\s,\[])", line)
            if match:
                return int(match.group(1)), int(match.group(2))
    raise RuntimeError(f"Could not probe video dimensions for {video_path}")


def probe_video_fps(
    video_path: Path,
    ffprobe_bin: Optional[str] = None,
    ffmpeg_bin: Optional[str] = None,
) -> float:
    """Returns native frame rate (fps) of the primary video stream, defaulting to 30.0."""
    fp = resolve_ffprobe_bin(ffprobe_bin or "")
    if fp:
        try:
            out = subprocess.check_output(
                [
                    fp,
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=r_frame_rate,avg_frame_rate",
                    "-of",
                    "json",
                    str(video_path),
                ],
                stderr=subprocess.PIPE,
            ).decode("utf-8")
            stream = json.loads(out)["streams"][0]
            for key in ("avg_frame_rate", "r_frame_rate"):
                rate_str = str(stream.get(key, "")).strip()
                if "/" in rate_str:
                    num, den = rate_str.split("/", 1)
                    if float(den) > 0 and float(num) > 0:
                        return float(num) / float(den)
        except Exception:
            pass

    ff = resolve_ffmpeg_bin(ffmpeg_bin or "")
    info = _inspect_with_ffmpeg(video_path, ff)
    for line in info.splitlines():
        if "Video:" in line:
            match = re.search(r",\s*(\d+(?:\.\d+)?)\s+fps\b", line)
            if match:
                fps_val = float(match.group(1))
                if fps_val > 0:
                    return fps_val
    return 30.0


def _resolve_target_fps(
    video_path: Path,
    ffprobe_bin: Optional[str] = None,
    ffmpeg_bin: Optional[str] = None,
) -> int:
    """Preserves native fps up to 60fps (clamped to [24, 60])."""
    src_fps = probe_video_fps(video_path, ffprobe_bin=ffprobe_bin, ffmpeg_bin=ffmpeg_bin)
    return min(60, max(24, int(round(src_fps))))


def _has_audio_stream(
    media_path: Path,
    ffprobe_bin: Optional[str] = None,
    ffmpeg_bin: Optional[str] = None,
) -> bool:
    fp = resolve_ffprobe_bin(ffprobe_bin or "")
    if fp:
        cmd = [
            fp,
            "-v",
            "error",
            "-select_streams",
            "a",
            "-show_entries",
            "stream=index",
            "-of",
            "json",
            str(media_path),
        ]
        out = subprocess.check_output(cmd, stderr=subprocess.PIPE).decode("utf-8")
        data = json.loads(out)
        return bool(data.get("streams"))

    ff = resolve_ffmpeg_bin(ffmpeg_bin or "")
    info = _inspect_with_ffmpeg(media_path, ff)
    return bool(re.search(r"Stream\s+#\d+:\d+.*:\s+Audio:", info))


def detect_leading_silence(
    media_path: Path,
    start_sec: float = 0.0,
    duration_sec: float = 10.0,
    ffmpeg_bin: str = "",
    min_silence_sec: float = 0.35,
    noise_db: float = -36.0,
) -> float:
    """Returns seconds of leading dead air (> min_silence_sec) to trim at start_sec, leaving 0.08s lead-in."""
    if duration_sec <= 2.0:
        return 0.0
    ff = resolve_ffmpeg_bin(ffmpeg_bin)
    probe_dur = min(duration_sec, 8.0)
    cmd = [
        ff,
        "-hide_banner",
        "-ss",
        f"{max(0.0, start_sec):.3f}",
        "-t",
        f"{probe_dur:.3f}",
        "-i",
        str(media_path),
        "-vn",
        "-af",
        f"silencedetect=noise={noise_db:.1f}dB:d={min_silence_sec:.2f}",
        "-f",
        "null",
        "-",
    ]
    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30)
    except Exception:
        return 0.0

    stderr = proc.stderr.decode("utf-8", errors="replace")
    m_start = re.search(r"silence_start:\s*(-?\d+(?:\.\d+)?)", stderr)
    m_end = re.search(r"silence_end:\s*(\d+(?:\.\d+)?)", stderr)
    if not m_start or not m_end:
        return 0.0

    s_start = float(m_start.group(1))
    s_end = float(m_end.group(1))
    if s_start <= 0.15 and s_end > min_silence_sec and (duration_sec - s_end) >= 2.0:
        return round(max(0.0, s_end - 0.08), 3)
    return 0.0


def _format_ass_time(seconds: float) -> str:
    seconds = max(0.0, seconds)
    hrs = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    cs = int(round((seconds - int(seconds)) * 100))
    if cs == 100:
        secs += 1
        cs = 0
    return f"{hrs}:{mins:02d}:{secs:02d}.{cs:02d}"


def _escape_ass_text(text: str) -> str:
    return (
        text.replace("\\", r"\\")
        .replace("{", r"\{")
        .replace("}", r"\}")
        .replace("\n", r"\N")
    )


def _wrap_headline_two_lines(text: str, max_line_chars: int = 22) -> str:
    """Wraps a short headline cleanly onto at most 2 lines for the top Shorts banner."""
    cleaned = " ".join((text or "").split())
    if len(cleaned) <= max_line_chars:
        return _escape_ass_text(cleaned)
    words = cleaned.split()
    if len(words) <= 1:
        return _escape_ass_text(cleaned)
    best_split = 1
    best_diff = 10**9
    for idx in range(1, len(words)):
        line1 = " ".join(words[:idx])
        line2 = " ".join(words[idx:])
        diff = abs(len(line1) - len(line2))
        if diff < best_diff:
            best_diff = diff
            best_split = idx
    line1 = _escape_ass_text(" ".join(words[:best_split]))
    line2 = _escape_ass_text(" ".join(words[best_split:]))
    return f"{line1}\\N{line2}"


def _format_karaoke_burst(words: List[str], active_idx: int) -> str:
    """Formats a 2-3 word burst with bright-yellow active highlight and crisp white inactive text."""
    parts: List[str] = []
    for idx, word in enumerate(words):
        escaped = _escape_ass_text(word)
        if idx == active_idx:
            parts.append(f"{{\\c&H0000FFFF&}}{escaped}{{\\c&H00FFFFFF&}}")
        else:
            parts.append(escaped)
    return " ".join(parts)


def build_ass_subtitles(
    segments: List[TranscriptSegment],
    clip_start: float,
    clip_end: float,
    hook_banner: str,
    out_ass: Path,
    banner_duration: Optional[float] = None,
) -> Path:
    """Creates a 1080x1920 ASS subtitle file with top banner + 2-3 word karaoke captions."""
    header = """[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Caption,Arial,68,&H00FFFFFF,&H0000FFFF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,6,2,2,100,120,420,1
Style: Banner,Arial,48,&H00FFFFFF,&H00FFFFFF,&HC0101010,&HC0101010,-1,0,0,0,100,100,0,0,3,16,2,8,80,80,160,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = [header]
    duration = max(0.5, clip_end - clip_start)

    if hook_banner.strip():
        banner_end = min(duration, banner_duration if banner_duration is not None else 4.5)
        lines.append(
            f"Dialogue: 1,{_format_ass_time(0.0)},{_format_ass_time(banner_end)},"
            f"Banner,,0,0,0,,{_wrap_headline_two_lines(hook_banner.strip())}\n"
        )

    prev_caption_end = 0.0
    for seg in segments:
        if seg.end <= clip_start or seg.start >= clip_end:
            continue
        rel_start = max(0.0, seg.start - clip_start)
        rel_end = min(duration, seg.end - clip_start)
        if rel_end <= rel_start:
            continue

        if seg.words:
            word_items = [
                w for w in seg.words if w.end > clip_start and w.start < clip_end and w.word.strip()
            ]
        else:
            raw_tokens = [tok for tok in seg.text.split() if tok.strip()]
            word_items = []
            if raw_tokens:
                step = (rel_end - rel_start) / float(len(raw_tokens))
                for i, tok in enumerate(raw_tokens):
                    word_items.append(
                        WordStamp(
                            word=tok,
                            start=clip_start + rel_start + i * step,
                            end=clip_start + rel_start + (i + 1) * step,
                        )
                    )

        # Group into 2-3 word bursts for high-retention Shorts readability
        burst_size = 3
        for idx in range(0, len(word_items), burst_size):
            burst = word_items[idx : idx + burst_size]
            burst_words = [w.word.strip() for w in burst]
            for w_i, w in enumerate(burst):
                ev_start = max(prev_caption_end, max(0.0, w.start - clip_start))
                if w_i < len(burst) - 1:
                    next_start = max(ev_start + 0.05, burst[w_i + 1].start - clip_start)
                    ev_end = min(duration, next_start)
                else:
                    ev_end = min(duration, max(ev_start + 0.20, w.end - clip_start))
                if ev_end <= ev_start:
                    ev_end = min(duration, ev_start + 0.08)
                if ev_end <= ev_start:
                    continue
                prev_caption_end = ev_end
                karaoke_text = _format_karaoke_burst(burst_words, w_i)
                lines.append(
                    f"Dialogue: 0,{_format_ass_time(ev_start)},{_format_ass_time(ev_end)},"
                    f"Caption,,0,0,0,,{karaoke_text}\n"
                )

    out_ass.parent.mkdir(parents=True, exist_ok=True)
    out_ass.write_text("".join(lines), encoding="utf-8")
    return out_ass


def _escape_ffmpeg_filter_path(path: Path) -> str:
    # Escape colons and backslashes for FFmpeg filtergraphs (Windows + Linux safe)
    raw = str(path.resolve()).replace("\\", "/")
    return raw.replace(":", r"\:").replace("'", r"\'")


def _codec_args(codec: str, x264_preset: str = "medium", x264_crf: str = "18") -> List[str]:
    if codec == "h264_nvenc":
        return [
            "-c:v",
            "h264_nvenc",
            "-preset",
            "p5",
            "-rc",
            "vbr",
            "-cq",
            "19",
            "-b:v",
            "8M",
            "-maxrate",
            "12M",
        ]
    if codec == "h264_qsv":
        return [
            "-c:v",
            "h264_qsv",
            "-preset",
            "medium",
            "-global_quality",
            "20",
            "-b:v",
            "8M",
            "-maxrate",
            "12M",
        ]
    if codec == "h264_amf":
        return [
            "-c:v",
            "h264_amf",
            "-quality",
            "balanced",
            "-rc",
            "cqp",
            "-qp_i",
            "19",
            "-qp_p",
            "20",
            "-b:v",
            "8M",
        ]
    if codec == "h264_videotoolbox":
        return ["-c:v", "h264_videotoolbox", "-q:v", "65", "-b:v", "8M"]
    if codec == "h264_mf":
        return ["-c:v", "h264_mf", "-rate_control", "quality", "-quality", "80", "-b:v", "8M"]
    if codec == "libx264":
        return ["-c:v", "libx264", "-preset", x264_preset, "-crf", x264_crf]
    raise ValueError(f"Unsupported video codec: {codec}")


VALID_CLIP_LAYOUTS = {"zoom_fill", "blur_fit", "split_cam"}


def _build_layout_filter(
    in_label: str,
    out_label: str,
    tag: str,
    layout: str,
    is_portrait: bool,
) -> str:
    """Builds a 1080x1920 vertical framing filtergraph (zoom_fill, blur_fit, or split_cam)."""
    mode = layout if layout in VALID_CLIP_LAYOUTS else "zoom_fill"
    if is_portrait and mode != "split_cam":
        return (
            f"{in_label}split=2[{tag}_bg][{tag}_fg];"
            f"[{tag}_bg]scale=270:480:force_original_aspect_ratio=increase,"
            f"crop=270:480,boxblur=6:2,scale=1080:1920:flags=bilinear,eq=brightness=-0.18:saturation=0.85[{tag}_bg_b];"
            f"[{tag}_fg]scale=1080:1920:force_original_aspect_ratio=decrease[{tag}_fg_fit];"
            f"[{tag}_bg_b][{tag}_fg_fit]overlay=(W-w)/2:(H-h)/2,setsar=1{out_label}"
        )

    if mode == "split_cam":
        return (
            f"{in_label}split=2[{tag}_cam][{tag}_play];"
            f"[{tag}_cam]crop=w=iw*0.32:h=ih*0.36:x=0:y=0,"
            f"scale=1080:730:force_original_aspect_ratio=increase,crop=1080:730,setsar=1[{tag}_top];"
            f"[{tag}_play]scale=1080:1190:force_original_aspect_ratio=increase,"
            f"crop=1080:1190,setsar=1[{tag}_bot];"
            f"[{tag}_top][{tag}_bot]vstack=inputs=2,"
            f"drawbox=x=0:y=728:w=1080:h=4:color=0x111111:t=fill,setsar=1{out_label}"
        )

    if mode == "blur_fit":
        return (
            f"{in_label}split=2[{tag}_bg][{tag}_fg];"
            f"[{tag}_bg]scale=270:480:force_original_aspect_ratio=increase,"
            f"crop=270:480,boxblur=6:2,scale=1080:1920:flags=bilinear[{tag}_bg_b];"
            f"[{tag}_fg]scale=1080:1920:force_original_aspect_ratio=decrease[{tag}_fg_fit];"
            f"[{tag}_bg_b][{tag}_fg_fit]overlay=(W-w)/2:(H-h)/2,setsar=1{out_label}"
        )

    return (
        f"{in_label}split=2[{tag}_bg][{tag}_fg];"
        f"[{tag}_bg]scale=270:480:force_original_aspect_ratio=increase,"
        f"crop=270:480,boxblur=7:2,scale=1080:1920:flags=bilinear,eq=brightness=-0.22:saturation=0.82,"
        f"drawbox=x=6:y=268:w=1068:h=1392:color=black@0.60:t=fill[{tag}_bg_b];"
        f"[{tag}_fg]scale=1056:1380:force_original_aspect_ratio=increase,"
        f"crop=1056:1380,pad=1062:1386:3:3:color=0x2A2A2A[{tag}_fg_fit];"
        f"[{tag}_bg_b][{tag}_fg_fit]overlay=(W-w)/2:(H-h)/2,setsar=1{out_label}"
    )


def _build_segment_audio_filter(
    input_idx: Optional[int],
    out_label: str,
    seg_dur: float,
    is_tts: bool = False,
    fade_sec: float = 0.15,
) -> str:
    """Builds a loudness-normalized (-14 LUFS), 48 kHz stereo audio filter with smooth boundary fades."""
    if input_idx is None:
        return f"anullsrc=r=48000:cl=stereo,atrim=0:{seg_dur:.3f},asetpts=PTS-STARTPTS[{out_label}]"

    fade_d = min(fade_sec, max(0.02, seg_dur * 0.25))
    fade_out_st = max(0.0, seg_dur - fade_d)
    chain: List[str] = []
    if is_tts:
        chain.append("acompressor=threshold=-20dB:ratio=3:attack=5:release=50")
    chain.extend(
        [
            "loudnorm=I=-14:TP=-1.5:LRA=11",
            "aresample=48000",
            "aformat=sample_fmts=fltp:channel_layouts=stereo",
            f"apad=whole_dur={seg_dur:.3f}",
            f"atrim=0:{seg_dur:.3f}",
            f"afade=t=in:st=0:d={fade_d:.3f}",
            f"afade=t=out:st={fade_out_st:.3f}:d={fade_d:.3f}",
            "asetpts=PTS-STARTPTS",
        ]
    )
    return f"[{input_idx}:a]{','.join(chain)}[{out_label}]"


class ShortsVideoEditor:
    """Renders 1080x1920 vertical Shorts with captions, NVENC/x264, and audio mixing."""

    def __init__(
        self,
        video_codec: str = "auto",
        ffmpeg_bin: str = "",
        ffprobe_bin: str = "",
        clip_layout: str = "zoom_fill",
        hardware_profile: str = "auto",
    ) -> None:
        self.video_codec = video_codec.lower()
        self.ffmpeg_bin = ffmpeg_bin
        self.ffprobe_bin = ffprobe_bin
        self.hardware_profile = (hardware_profile or "auto").strip().lower()
        layout_norm = (clip_layout or "zoom_fill").strip().lower()
        self.clip_layout = layout_norm if layout_norm in VALID_CLIP_LAYOUTS else "zoom_fill"

    def _supports_nvenc(self, ff: str) -> bool:
        try:
            proc = subprocess.run(
                [ff, "-hide_banner", "-encoders"],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                timeout=5,
            )
            return b"h264_nvenc" in proc.stdout
        except Exception:
            return False

    def _resolve_codec_plan(self, ff: str) -> Tuple[List[str], str, str]:
        from .hardware import build_optimization_plan, detect_hardware

        snap = detect_hardware(override=self.hardware_profile, ffmpeg_bin=ff)  # type: ignore[arg-type]
        plan = build_optimization_plan(snap)
        if self.video_codec == "auto":
            return list(plan.ffmpeg_codec_plan), plan.ffmpeg_x264_preset, plan.ffmpeg_x264_crf
        return [self.video_codec], plan.ffmpeg_x264_preset, plan.ffmpeg_x264_crf

    def render_short(
        self,
        source_video: Path,
        output_video: Path,
        start_sec: float,
        end_sec: float,
        segments: List[TranscriptSegment],
        hook_banner: str = "",
        commentary_wav: Optional[Path] = None,
        max_duration_sec: float = 58.0,
    ) -> float:
        ff = resolve_ffmpeg_bin(self.ffmpeg_bin)
        clip_duration = min(max_duration_sec, max(1.0, end_sec - start_sec))
        adjusted_end = start_sec + clip_duration

        output_video.parent.mkdir(parents=True, exist_ok=True)
        ass_path = output_video.with_suffix(".ass")
        build_ass_subtitles(
            segments=segments,
            clip_start=start_sec,
            clip_end=adjusted_end,
            hook_banner=hook_banner,
            out_ass=ass_path,
        )
        ass_filter_path = _escape_ffmpeg_filter_path(ass_path)
        src_w, src_h = probe_video_dimensions(
            source_video, ffprobe_bin=self.ffprobe_bin, ffmpeg_bin=ff
        )
        is_portrait = src_w <= src_h
        target_fps = _resolve_target_fps(
            source_video, ffprobe_bin=self.ffprobe_bin, ffmpeg_bin=ff
        )

        # Smart 9:16 layout + ASS captions
        layout_chain = _build_layout_filter(
            "[0:v]", "[v_framed]", "main", self.clip_layout, is_portrait
        )
        video_filter = (
            f"{layout_chain};"
            f"[v_framed]ass='{ass_filter_path}',fps={target_fps},format=yuv420p[vout]"
        )

        has_src_audio = _has_audio_stream(
            source_video, ffprobe_bin=self.ffprobe_bin, ffmpeg_bin=ff
        )
        base_cmd: List[str] = [
            ff,
            "-y",
            "-ss",
            f"{start_sec:.3f}",
            "-t",
            f"{clip_duration:.3f}",
            "-i",
            str(source_video),
        ]

        if commentary_wav and commentary_wav.exists():
            base_cmd.extend(["-i", str(commentary_wav)])
            if has_src_audio:
                audio_filter = (
                    "[0:a]volume=0.22[orig_a];"
                    "[1:a]volume=1.15[comm_a];"
                    "[orig_a][comm_a]amix=inputs=2:duration=first:dropout_transition=2[aout]"
                )
                full_filter = f"{video_filter};{audio_filter}"
                map_args = ["-map", "[vout]", "-map", "[aout]"]
            else:
                full_filter = video_filter
                map_args = ["-map", "[vout]", "-map", "1:a"]
        else:
            full_filter = video_filter
            map_args = ["-map", "[vout]"]
            if has_src_audio:
                map_args.extend(["-map", "0:a"])

        codec_plan, x264_preset, x264_crf = self._resolve_codec_plan(ff)

        last_err = ""
        for codec in codec_plan:
            cmd = [
                *base_cmd,
                "-filter_complex",
                full_filter,
                *map_args,
                *_codec_args(codec, x264_preset=x264_preset, x264_crf=x264_crf),
                "-r",
                str(target_fps),
                "-c:a",
                "aac",
                "-b:a",
                "160k",
                "-movflags",
                "+faststart",
                "-shortest",
                str(output_video),
            ]
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            if proc.returncode == 0:
                return probe_duration(
                    output_video, ffprobe_bin=self.ffprobe_bin, ffmpeg_bin=ff
                )
            last_err = proc.stderr.decode("utf-8", errors="replace")[-800:]

        raise RuntimeError(f"FFmpeg render failed:\n{last_err}")

    @staticmethod
    def _extract_frame(ff: str, source_video: Path, timestamp_sec: float, out_png: Path) -> None:
        cmd = [
            ff,
            "-y",
            "-ss",
            f"{max(0.0, timestamp_sec):.3f}",
            "-i",
            str(source_video),
            "-frames:v",
            "1",
            str(out_png),
        ]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if proc.returncode != 0 or not out_png.exists():
            err_tail = proc.stderr.decode("utf-8", errors="replace")[-500:]
            raise RuntimeError(f"FFmpeg frame extraction failed at {timestamp_sec:.2f}s:\n{err_tail}")

    def render_clipper_sandwich(
        self,
        source_video: Path,
        output_video: Path,
        start_sec: float,
        end_sec: float,
        segments: List[TranscriptSegment],
        top_headline: str = "",
        intro_wav: Optional[Path] = None,
        outro_wav: Optional[Path] = None,
        max_duration_sec: float = 58.0,
        clip_layout: Optional[str] = None,
        trim_leading_silence: bool = True,
    ) -> SandwichRenderResult:
        """Renders 3-part sequential Short: Intro Hook -> 100% Streamer Clip -> Outro Reaction."""
        ff = resolve_ffmpeg_bin(self.ffmpeg_bin)
        output_video.parent.mkdir(parents=True, exist_ok=True)
        active_layout = (
            clip_layout.strip().lower()
            if clip_layout and clip_layout.strip().lower() in VALID_CLIP_LAYOUTS
            else self.clip_layout
        )

        has_src_audio = _has_audio_stream(
            source_video, ffprobe_bin=self.ffprobe_bin, ffmpeg_bin=ff
        )
        raw_clip_dur = max(1.0, end_sec - start_sec)
        if trim_leading_silence and has_src_audio:
            trim_offset = detect_leading_silence(
                source_video,
                start_sec=start_sec,
                duration_sec=raw_clip_dur,
                ffmpeg_bin=ff,
            )
            min_keep = min(12.0, raw_clip_dur) if raw_clip_dur >= 12.0 else max(2.0, raw_clip_dur * 0.5)
            if trim_offset > 0.0 and (end_sec - (start_sec + trim_offset)) >= min_keep:
                start_sec = round(start_sec + trim_offset, 3)
                raw_clip_dur = max(1.0, end_sec - start_sec)

        intro_wav_dur = (
            probe_duration(intro_wav, ffprobe_bin=self.ffprobe_bin, ffmpeg_bin=ff)
            if intro_wav and intro_wav.exists()
            else 0.0
        )
        outro_wav_dur = (
            probe_duration(outro_wav, ffprobe_bin=self.ffprobe_bin, ffmpeg_bin=ff)
            if outro_wav and outro_wav.exists()
            else 0.0
        )

        intro_seg_dur = round(intro_wav_dur + 0.2, 3) if intro_wav_dur > 0 else 3.0
        outro_seg_dur = round(outro_wav_dur + 0.3, 3) if outro_wav_dur > 0 else 4.0

        # Ensure total duration <= max_duration_sec without truncating TTS
        budget_for_main = max_duration_sec - intro_seg_dur - outro_seg_dur
        if budget_for_main < 1.0:
            scale = max_duration_sec / max(1.0, intro_seg_dur + outro_seg_dur + 1.0)
            intro_seg_dur = round(intro_seg_dur * scale, 3)
            outro_seg_dur = round(outro_seg_dur * scale, 3)
            main_seg_dur = round(max(1.0, max_duration_sec - intro_seg_dur - outro_seg_dur), 3)
        else:
            main_seg_dur = round(min(raw_clip_dur, budget_for_main), 3)

        adjusted_end = start_sec + main_seg_dur

        ass_path = output_video.with_suffix(".ass")
        build_ass_subtitles(
            segments=segments,
            clip_start=start_sec,
            clip_end=adjusted_end,
            hook_banner=top_headline,
            out_ass=ass_path,
            banner_duration=main_seg_dur,
        )
        ass_filter_path = _escape_ffmpeg_filter_path(ass_path)

        src_w, src_h = probe_video_dimensions(
            source_video, ffprobe_bin=self.ffprobe_bin, ffmpeg_bin=ff
        )
        is_portrait = src_w <= src_h
        target_fps = _resolve_target_fps(
            source_video, ffprobe_bin=self.ffprobe_bin, ffmpeg_bin=ff
        )

        intro_png = output_video.with_name(f"{output_video.stem}_intro_frame.png")
        outro_png = output_video.with_name(f"{output_video.stem}_outro_frame.png")
        self._extract_frame(ff, source_video, start_sec, intro_png)
        self._extract_frame(ff, source_video, max(start_sec, adjusted_end - 0.15), outro_png)

        try:
            cmd_inputs: List[str] = [
                ff,
                "-y",
                "-ss",
                f"{start_sec:.3f}",
                "-t",
                f"{main_seg_dur:.3f}",
                "-i",
                str(source_video),
                "-i",
                str(intro_png),
                "-i",
                str(outro_png),
            ]
            next_idx = 3
            intro_a_idx: Optional[int] = None
            outro_a_idx: Optional[int] = None
            if intro_wav and intro_wav.exists():
                cmd_inputs.extend(["-i", str(intro_wav)])
                intro_a_idx = next_idx
                next_idx += 1
            if outro_wav and outro_wav.exists():
                cmd_inputs.extend(["-i", str(outro_wav)])
                outro_a_idx = next_idx
                next_idx += 1

            intro_frames = max(15, int(round(intro_seg_dur * target_fps)))
            outro_frames = max(15, int(round(outro_seg_dur * target_fps)))

            # Segment A: framed teaser frame + intro.wav ONLY (compressed & -14 LUFS)
            seg_a_layout = _build_layout_filter(
                "[1:v]", "[va_framed]", "a", active_layout, is_portrait
            )
            seg_a_v = (
                f"{seg_a_layout};"
                f"[va_framed]boxblur=6:2,setsar=1,"
                f"zoompan=z='min(1.12,1.0+0.12*on/{intro_frames})':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
                f"d={intro_frames}:s=1080x1920:fps={target_fps},trim=0:{intro_seg_dur:.3f},setpts=PTS-STARTPTS,format=yuv420p[va]"
            )
            seg_a_a = _build_segment_audio_filter(
                intro_a_idx, "aa", intro_seg_dur, is_tts=True, fade_sec=0.15
            )

            # Segment B: 100% original streamer clip + top banner + karaoke captions (NO TTS overlap)
            seg_b_layout = _build_layout_filter(
                "[0:v]", "[vb_framed]", "b", active_layout, is_portrait
            )
            seg_b_v = (
                f"{seg_b_layout};"
                f"[vb_framed]ass='{ass_filter_path}',fps={target_fps},setsar=1,"
                f"trim=0:{main_seg_dur:.3f},setpts=PTS-STARTPTS,format=yuv420p[vb]"
            )
            seg_b_a = _build_segment_audio_filter(
                0 if has_src_audio else None, "ab", main_seg_dur, is_tts=False, fade_sec=0.15
            )

            # Segment C: final reaction frame slow zoom-in + outro.wav ONLY (compressed & -14 LUFS)
            seg_c_layout = _build_layout_filter(
                "[2:v]", "[vc_framed]", "c", active_layout, is_portrait
            )
            seg_c_v = (
                f"{seg_c_layout};"
                f"[vc_framed]setsar=1,"
                f"zoompan=z='min(1.12,1.0+0.12*on/{outro_frames})':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
                f"d={outro_frames}:s=1080x1920:fps={target_fps},trim=0:{outro_seg_dur:.3f},setpts=PTS-STARTPTS,format=yuv420p[vc]"
            )
            seg_c_a = _build_segment_audio_filter(
                outro_a_idx, "ac", outro_seg_dur, is_tts=True, fade_sec=0.15
            )

            full_filter = (
                f"{seg_a_v};{seg_a_a};{seg_b_v};{seg_b_a};{seg_c_v};{seg_c_a};"
                "[va][aa][vb][ab][vc][ac]concat=n=3:v=1:a=1[vout][aout]"
            )

            codec_plan, x264_preset, x264_crf = self._resolve_codec_plan(ff)

            last_err = ""
            for codec in codec_plan:
                cmd = [
                    *cmd_inputs,
                    "-filter_complex",
                    full_filter,
                    "-map",
                    "[vout]",
                    "-map",
                    "[aout]",
                    *_codec_args(codec, x264_preset=x264_preset, x264_crf=x264_crf),
                    "-r",
                    str(target_fps),
                    "-c:a",
                    "aac",
                    "-ar",
                    "48000",
                    "-ac",
                    "2",
                    "-b:a",
                    "160k",
                    "-movflags",
                    "+faststart",
                    str(output_video),
                ]
                proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                if proc.returncode == 0:
                    total_dur = probe_duration(
                        output_video, ffprobe_bin=self.ffprobe_bin, ffmpeg_bin=ff
                    )
                    return SandwichRenderResult(
                        total_duration_sec=round(total_dur, 3),
                        intro_duration_sec=intro_seg_dur,
                        main_duration_sec=main_seg_dur,
                        outro_duration_sec=outro_seg_dur,
                    )
                last_err = proc.stderr.decode("utf-8", errors="replace")[-800:]

            raise RuntimeError(f"FFmpeg sandwich render failed:\n{last_err}")
        finally:
            for tmp_png in (intro_png, outro_png):
                if tmp_png.exists():
                    try:
                        tmp_png.unlink()
                    except OSError:
                        pass
