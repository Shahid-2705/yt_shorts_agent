"""TTS engine for commentary voiceovers (Edge TTS primary with Piper/pyttsx3 local fallback)."""

from __future__ import annotations

import asyncio
import concurrent.futures
import shutil
import subprocess
import wave
from pathlib import Path
from typing import Optional

from .config import Settings
from .video_editor import resolve_ffmpeg_bin


def get_wav_duration(wav_path: Path) -> float:
    with wave.open(str(wav_path), "rb") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate()
        return frames / float(rate) if rate else 0.0


def resolve_piper_bin(piper_bin: str) -> Optional[Path]:
    """Resolves either a PATH command or an explicit executable path to Piper."""
    if not piper_bin or not piper_bin.strip():
        return None
    candidate = Path(piper_bin)
    if candidate.is_file():
        return candidate.resolve()
    which_path = shutil.which(piper_bin)
    if which_path:
        return Path(which_path).resolve()
    return None


def _run_async(coro) -> None:
    """Runs a coroutine safely whether or not an event loop is already active."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        asyncio.run(coro)
        return
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(asyncio.run, coro).result()


class LocalTTSEngine:
    """Synthesizes narration via Edge TTS (primary) with Piper -> pyttsx3 fallback."""

    def __init__(self, settings: Settings) -> None:
        self.backend = settings.tts_backend
        self.edge_voice = settings.edge_tts_voice
        self.edge_rate = settings.edge_tts_rate
        self.ffmpeg_bin = settings.ffmpeg_bin
        self.piper_bin = settings.piper_bin
        self.piper_model_path = Path(settings.piper_model_path)
        self.last_backend_used: Optional[str] = None

    def _synthesize_edge(self, cleaned: str, output_wav: Path) -> float:
        import aiohttp
        import edge_tts
        import socket

        tmp_mp3 = output_wav.with_name(f"{output_wav.stem}_edge_tmp.mp3")

        async def _save_edge() -> None:
            # Force IPv4 to avoid 10s+ Windows IPv6 handshake timeouts on speech.platform.bing.com
            last_exc: Optional[Exception] = None
            for attempt in range(2):
                connector = aiohttp.TCPConnector(family=socket.AF_INET)
                try:
                    comm = edge_tts.Communicate(
                        cleaned,
                        voice=self.edge_voice,
                        rate=self.edge_rate,
                        connector=connector,
                    )
                    await comm.save(str(tmp_mp3))
                    return
                except Exception as exc:
                    last_exc = exc
                    if attempt == 0:
                        await asyncio.sleep(0.25)
                finally:
                    await connector.close()
            if last_exc is not None:
                raise last_exc

        try:
            _run_async(_save_edge())
            if not tmp_mp3.exists() or tmp_mp3.stat().st_size == 0:
                raise RuntimeError("edge-tts produced an empty audio file.")

            ff = resolve_ffmpeg_bin(self.ffmpeg_bin)
            trim_filter = (
                "silenceremove=start_periods=1:start_threshold=-45dB,"
                "areverse,"
                "silenceremove=start_periods=1:start_threshold=-45dB,"
                "areverse"
            )
            subprocess.run(
                [
                    ff,
                    "-y",
                    "-i",
                    str(tmp_mp3),
                    "-af",
                    trim_filter,
                    "-ar",
                    "48000",
                    "-ac",
                    "1",
                    "-c:a",
                    "pcm_s16le",
                    str(output_wav),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            dur = get_wav_duration(output_wav)
            if dur < 0.05:
                # Guard against silence trimmer stripping very quiet short utterances
                subprocess.run(
                    [
                        ff,
                        "-y",
                        "-i",
                        str(tmp_mp3),
                        "-ar",
                        "48000",
                        "-ac",
                        "1",
                        "-c:a",
                        "pcm_s16le",
                        str(output_wav),
                    ],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                )
                dur = get_wav_duration(output_wav)
            if dur <= 0.0:
                raise RuntimeError("edge-tts conversion yielded zero-duration WAV.")
            return dur
        finally:
            if tmp_mp3.exists():
                try:
                    tmp_mp3.unlink()
                except OSError:
                    pass

    def _synthesize_piper(self, piper_exe: Path, cleaned: str, output_wav: Path) -> float:
        subprocess.run(
            [
                str(piper_exe),
                "--model",
                str(self.piper_model_path.resolve()),
                "--output_file",
                str(output_wav.resolve()),
            ],
            cwd=str(piper_exe.parent),
            input=cleaned.encode("utf-8"),
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        return get_wav_duration(output_wav)

    @staticmethod
    def _synthesize_pyttsx3(cleaned: str, output_wav: Path) -> float:
        import pyttsx3

        engine = pyttsx3.init()
        try:
            engine.setProperty("rate", 175)
            engine.save_to_file(cleaned, str(output_wav))
            engine.runAndWait()
        finally:
            try:
                engine.stop()
            except Exception:
                pass
        if not output_wav.exists() or output_wav.stat().st_size == 0:
            raise RuntimeError("pyttsx3 failed to produce a non-empty WAV file.")
        return get_wav_duration(output_wav)

    def _synthesize_piper_or_pyttsx3(self, cleaned: str, output_wav: Path) -> float:
        piper_exe = resolve_piper_bin(self.piper_bin)
        piper_ready = (piper_exe is not None) and self.piper_model_path.exists()
        if piper_ready and piper_exe is not None:
            try:
                dur = self._synthesize_piper(piper_exe, cleaned, output_wav)
                self.last_backend_used = "piper"
                return dur
            except Exception:
                pass
        dur = self._synthesize_pyttsx3(cleaned, output_wav)
        self.last_backend_used = "pyttsx3"
        return dur

    def synthesize(self, text: str, output_wav: Path) -> Optional[float]:
        """Generates a WAV file and returns its duration in seconds (or None if disabled)."""
        cleaned = " ".join(text.split())
        if not cleaned or self.backend == "none":
            self.last_backend_used = None
            return None

        output_wav.parent.mkdir(parents=True, exist_ok=True)

        if self.backend == "edge":
            try:
                dur = self._synthesize_edge(cleaned, output_wav)
                self.last_backend_used = "edge"
                return dur
            except Exception:
                return self._synthesize_piper_or_pyttsx3(cleaned, output_wav)

        if self.backend == "piper":
            return self._synthesize_piper_or_pyttsx3(cleaned, output_wav)

        if self.backend == "pyttsx3":
            dur = self._synthesize_pyttsx3(cleaned, output_wav)
            self.last_backend_used = "pyttsx3"
            return dur

        raise ValueError(f"Unsupported TTS_BACKEND: {self.backend}")
