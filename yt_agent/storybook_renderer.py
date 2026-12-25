"""FFmpeg 7.1 animated Kids Storybook renderer (Ken Burns + xfade + Piper + Whisper ASS)."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import List, Optional

from .config import Settings
from .state import KidsEpisodePlan, KidsScene, TranscriptSegment
from .transcriber import LocalTranscriber
from .tts_engine import LocalTTSEngine
from .video_editor import (
    _codec_args,
    _escape_ass_text,
    _escape_ffmpeg_filter_path,
    _format_ass_time,
    probe_duration,
    resolve_ffmpeg_bin,
)


def build_kids_ass_subtitles(
    segments: List[TranscriptSegment],
    hook_banner: str,
    total_duration: float,
    out_ass: Path,
) -> Path:
    """Creates bright, large, kid-friendly 3-word ASS captions (Arial, high contrast)."""
    header = """[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: KidsCaption,Arial,74,&H0000EAFF,&H00FFFFFF,&H00141414,&H90000000,-1,0,0,0,100,100,1,0,1,7,3,2,70,70,320,1
Style: KidsBanner,Arial,54,&H00FFFFFF,&H00FFFFFF,&H00FF7B00,&HE0FF7B00,-1,0,0,0,100,100,0,0,3,18,0,8,60,60,155,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = [header]
    if hook_banner.strip():
        banner_end = min(total_duration, 4.0)
        lines.append(
            f"Dialogue: 1,{_format_ass_time(0.0)},{_format_ass_time(banner_end)},"
            f"KidsBanner,,0,0,0,,{_escape_ass_text(hook_banner.strip().upper())}\n"
        )

    for seg in segments:
        if seg.words:
            chunk: List[str] = []
            c_start: Optional[float] = None
            for idx, w in enumerate(seg.words):
                if c_start is None:
                    c_start = max(0.0, w.start)
                chunk.append(w.word)
                is_last = idx == len(seg.words) - 1
                if len(chunk) >= 3 or is_last:
                    c_end = min(total_duration, max(c_start + 0.25, w.end))
                    lines.append(
                        f"Dialogue: 0,{_format_ass_time(c_start)},{_format_ass_time(c_end)},"
                        f"KidsCaption,,0,0,0,,{_escape_ass_text(' '.join(chunk))}\n"
                    )
                    chunk = []
                    c_start = None
        elif seg.text.strip():
            lines.append(
                f"Dialogue: 0,{_format_ass_time(max(0.0, seg.start))},"
                f"{_format_ass_time(min(total_duration, seg.end))},"
                f"KidsCaption,,0,0,0,,{_escape_ass_text(seg.text.strip())}\n"
            )

    out_ass.parent.mkdir(parents=True, exist_ok=True)
    out_ass.write_text("".join(lines), encoding="utf-8")
    return out_ass


def _zoompan_filter(scene: KidsScene, idx: int, fps: int = 30) -> str:
    frames = max(15, int(round(scene.duration_sec * fps)))
    motion = scene.camera_motion
    if motion == "zoom_out":
        z_expr = f"max(1.0,1.12-0.12*on/{frames})"
        x_expr = "iw/2-(iw/zoom/2)"
        y_expr = "ih/2-(ih/zoom/2)"
    elif motion == "pan_left":
        z_expr = "1.10"
        x_expr = f"(iw-iw/zoom)*(1.0-on/{frames})"
        y_expr = "ih/2-(ih/zoom/2)"
    elif motion == "pan_right":
        z_expr = "1.10"
        x_expr = f"(iw-iw/zoom)*(on/{frames})"
        y_expr = "ih/2-(ih/zoom/2)"
    else:  # zoom_in
        z_expr = f"min(1.12,1.0+0.12*on/{frames})"
        x_expr = "iw/2-(iw/zoom/2)"
        y_expr = "ih/2-(ih/zoom/2)"

    return (
        f"[{idx}:v]scale=2160:3840:flags=lanczos,setsar=1,"
        f"zoompan=z='{z_expr}':x='{x_expr}':y='{y_expr}':"
        f"d={frames}:s=1080x1920:fps={fps},format=yuv420p[v{idx}]"
    )


def _find_bgm_file(bgm_dir: Path) -> Optional[Path]:
    if not bgm_dir.exists():
        return None
    exts = {".mp3", ".wav", ".m4a", ".ogg", ".aac"}
    for item in sorted(bgm_dir.iterdir()):
        if item.is_file() and item.suffix.lower() in exts:
            return item
    return None


class StorybookRenderer:
    """Synthesizes per-scene Piper TTS, animates Ken Burns scenes, and burns Whisper captions."""

    def __init__(
        self,
        settings: Settings,
        tts: LocalTTSEngine,
        transcriber: LocalTranscriber,
    ) -> None:
        self.settings = settings
        self.tts = tts
        self.transcriber = transcriber

    def _run_ffmpeg_with_codec(
        self,
        ff: str,
        base_cmd: List[str],
        output_path: Path,
        tail_args: List[str],
    ) -> None:
        from .hardware import build_optimization_plan, detect_hardware

        hw_override = getattr(self.settings, "hardware_profile", "auto")
        snap = detect_hardware(override=hw_override, ffmpeg_bin=ff)  # type: ignore[arg-type]
        plan = build_optimization_plan(snap)
        if self.settings.video_codec == "auto":
            codec_plan = list(plan.ffmpeg_codec_plan)
        else:
            codec_plan = [self.settings.video_codec]

        last_err = ""
        for codec in codec_plan:
            cmd = [
                *base_cmd,
                *_codec_args(
                    codec,
                    x264_preset=plan.ffmpeg_x264_preset,
                    x264_crf=plan.ffmpeg_x264_crf,
                ),
                *tail_args,
                str(output_path),
            ]
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            if proc.returncode == 0:
                return
            last_err = proc.stderr.decode("utf-8", errors="replace")[-800:]
        raise RuntimeError(f"FFmpeg storybook render failed:\n{last_err}")

    def synthesize_scene_audio(
        self,
        plan: KidsEpisodePlan,
        output_dir: Path,
        job_id: str,
        max_total_sec: float = 57.0,
    ) -> float:
        """Synthesizes per-scene WAVs and sets exact scene durations <= max_total_sec."""
        output_dir.mkdir(parents=True, exist_ok=True)
        pad_sec = 0.35
        raw_wav_durs: List[float] = []
        for scene in plan.scenes:
            wav_path = output_dir / f"{job_id}_scene_{scene.scene_id}.wav"
            dur = self.tts.synthesize(scene.narration, wav_path)
            if not dur or dur <= 0:
                raise RuntimeError(
                    f"TTS failed to synthesize scene {scene.scene_id} narration."
                )
            scene.audio_path = wav_path
            raw_wav_durs.append(dur)

        n = len(plan.scenes)
        xfade_sec = 0.25 if n > 1 else 0.0
        total_with_pad = sum(d + pad_sec for d in raw_wav_durs) - max(0, n - 1) * xfade_sec
        if total_with_pad > max_total_sec:
            # Reduce inter-scene breathing room before trimming anything else
            excess = total_with_pad - max_total_sec
            pad_sec = max(0.05, pad_sec - (excess / max(1, n)))

        for scene, wav_dur in zip(plan.scenes, raw_wav_durs):
            scene.duration_sec = round(wav_dur + pad_sec, 3)

        total_dur = sum(s.duration_sec for s in plan.scenes) - max(0, n - 1) * xfade_sec
        return round(total_dur, 3)

    def render_episode(
        self,
        plan: KidsEpisodePlan,
        output_video: Path,
        job_id: str,
    ) -> tuple[float, List[TranscriptSegment]]:
        """Renders animated Ken Burns storybook MP4, aligns captions via Whisper, and burns ASS."""
        ff = resolve_ffmpeg_bin(self.settings.ffmpeg_bin)
        output_video.parent.mkdir(parents=True, exist_ok=True)
        scenes = plan.scenes
        n = len(scenes)
        if n == 0:
            raise ValueError("KidsEpisodePlan has zero scenes.")

        xfade_dur = 0.25
        raw_video = output_video.with_name(f"{job_id}_raw_story.mp4")

        # Inputs: 0..n-1 are scene PNGs; n..2n-1 are scene WAVs; optional 2n is BGM
        cmd: List[str] = [ff, "-y"]
        for sc in scenes:
            if not sc.image_path or not sc.image_path.exists():
                raise FileNotFoundError(f"Missing scene image: {sc.image_path}")
            cmd.extend(["-i", str(sc.image_path)])
        for sc in scenes:
            if not sc.audio_path or not sc.audio_path.exists():
                raise FileNotFoundError(f"Missing scene audio: {sc.audio_path}")
            cmd.extend(["-i", str(sc.audio_path)])

        bgm_path = _find_bgm_file(self.settings.bgm_dir)
        if bgm_path:
            cmd.extend(["-stream_loop", "-1", "-i", str(bgm_path)])

        filter_parts: List[str] = []
        for idx, sc in enumerate(scenes):
            filter_parts.append(_zoompan_filter(sc, idx))
            a_idx = n + idx
            filter_parts.append(
                f"[{a_idx}:a]aresample=44100,aformat=channel_layouts=stereo,"
                f"apad=whole_dur={sc.duration_sec:.3f},atrim=0:{sc.duration_sec:.3f}[a{idx}]"
            )

        if n == 1:
            v_final_label = "[v0]"
            a_narr_label = "[a0]"
            expected_dur = scenes[0].duration_sec
        else:
            running_dur = scenes[0].duration_sec
            prev_v = "[v0]"
            prev_a = "[a0]"
            for idx in range(1, n):
                offset = max(0.1, running_dur - xfade_dur)
                out_v = "[vcat]" if idx == n - 1 else f"[vx{idx}]"
                out_a = "[anarr]" if idx == n - 1 else f"[ax{idx}]"
                filter_parts.append(
                    f"{prev_v}[v{idx}]xfade=transition=fade:duration={xfade_dur:.2f}:offset={offset:.3f}{out_v}"
                )
                filter_parts.append(
                    f"{prev_a}[a{idx}]acrossfade=d={xfade_dur:.2f}:c1=tri:c2=tri{out_a}"
                )
                prev_v = out_v
                prev_a = out_a
                running_dur = running_dur + scenes[idx].duration_sec - xfade_dur
            v_final_label = "[vcat]"
            a_narr_label = "[anarr]"
            expected_dur = running_dur

        if bgm_path:
            bgm_idx = 2 * n
            filter_parts.append(f"{a_narr_label}volume=1.05[narr_lvl]")
            filter_parts.append(f"[{bgm_idx}:a]aresample=44100,volume=0.12[bgm_lvl]")
            filter_parts.append(
                "[narr_lvl][bgm_lvl]amix=inputs=2:duration=first:dropout_transition=2[aout]"
            )
            a_final_label = "[aout]"
        else:
            a_final_label = a_narr_label

        filter_complex = ";".join(filter_parts)
        base_cmd = [
            *cmd,
            "-filter_complex",
            filter_complex,
            "-map",
            v_final_label,
            "-map",
            a_final_label,
        ]
        tail_args = [
            "-r",
            "30",
            "-c:a",
            "aac",
            "-b:a",
            "160k",
            "-t",
            f"{min(self.settings.max_short_duration_sec, expected_dur):.3f}",
        ]
        self._run_ffmpeg_with_codec(ff, base_cmd, raw_video, tail_args)

        # Stage 4: Word-level caption alignment via scoped faster-whisper (auto VRAM cleanup)
        segments = self.transcriber.transcribe(raw_video)
        raw_dur = probe_duration(
            raw_video, ffprobe_bin=self.settings.ffprobe_bin, ffmpeg_bin=ff
        )

        # Stage 5: Burn kid-friendly ASS captions into final 1080x1920 MP4
        ass_path = output_video.with_suffix(".ass")
        build_kids_ass_subtitles(
            segments=segments,
            hook_banner=plan.intro_hook_text,
            total_duration=raw_dur,
            out_ass=ass_path,
        )
        ass_filter_path = _escape_ffmpeg_filter_path(ass_path)
        burn_cmd = [
            ff,
            "-y",
            "-i",
            str(raw_video),
            "-vf",
            f"ass='{ass_filter_path}',format=yuv420p",
        ]
        burn_tail = [
            "-c:a",
            "copy",
            "-movflags",
            "+faststart",
        ]
        self._run_ffmpeg_with_codec(ff, burn_cmd, output_video, burn_tail)

        if raw_video.exists():
            raw_video.unlink()

        final_dur = probe_duration(
            output_video, ffprobe_bin=self.settings.ffprobe_bin, ffmpeg_bin=ff
        )
        return final_dur, segments
