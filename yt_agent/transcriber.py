"""Local speech-to-text transcription using faster-whisper with 3-tier hardware optimization."""

from __future__ import annotations

import gc
import os
from pathlib import Path
from typing import Any, List, Optional

from .config import Settings
from .hardware import build_optimization_plan, detect_hardware
from .state import TranscriptSegment, WordStamp


def release_cuda_vram() -> None:
    """Forces garbage collection and empties PyTorch CUDA cache if available."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
    except (ImportError, OSError):
        # OSError can happen on Windows if CTranslate2 already loaded a different CUDA/cuBLAS DLL.
        pass


class MissingTranscriberDependencyError(RuntimeError):
    """Raised when faster-whisper is not installed."""


class LocalTranscriber:
    """Scoped faster-whisper transcriber optimized for CPU-only, iGPU, and dGPU systems."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.hardware_profile = getattr(settings, "hardware_profile", "auto")
        self.model_name = settings.whisper_model
        self.device = settings.whisper_device
        self.compute_type = settings.whisper_compute_type

    def _resolve_runtime(self) -> tuple[str, str, str, int, int]:
        """Returns (model_name, device, compute_type, beam_size, cpu_threads)."""
        snap = detect_hardware(override=self.hardware_profile)  # type: ignore[arg-type]
        plan = build_optimization_plan(snap)

        # If user explicitly forced cpu/igpu profile, override default CUDA settings automatically.
        if snap.active_tier in ("cpu", "igpu"):
            model_name = plan.whisper_model if self.model_name == "medium" else self.model_name
            device = "cpu"
            compute_type = "int8"
            beam_size = plan.whisper_beam_size
            cpu_threads = plan.whisper_cpu_threads
            return model_name, device, compute_type, beam_size, cpu_threads

        # dGPU tier: honor explicit settings, or use CUDA plan
        device = self.device if self.device != "auto" else plan.whisper_device
        compute_type = self.compute_type
        if device == "cuda" and not snap.cuda_available:
            device = "cpu"
            compute_type = "int8"
        beam_size = plan.whisper_beam_size if device == "cuda" else 2
        cpu_threads = plan.whisper_cpu_threads
        return self.model_name, device, compute_type, beam_size, cpu_threads

    def _run_scoped_whisper(
        self,
        media_path: Path,
        device: str,
        compute_type: str,
        model_name: Optional[str] = None,
        beam_size: int = 5,
        cpu_threads: int = 0,
    ) -> List[TranscriptSegment]:
        """Loads WhisperModel in a local scope, transcribes, and frees VRAM/RAM before returning."""
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise MissingTranscriberDependencyError(
                "faster-whisper is not installed. Run: pip install --only-binary=:all: faster-whisper"
            ) from exc

        model: Any = None
        target_model = model_name or self.model_name
        threads = cpu_threads or max(1, (os.cpu_count() or 4) - 2)
        try:
            init_kwargs: dict[str, Any] = {
                "device": device,
                "compute_type": compute_type,
            }
            if device == "cpu":
                init_kwargs["cpu_threads"] = threads
            try:
                model = WhisperModel(target_model, **init_kwargs)
            except TypeError:
                init_kwargs.pop("cpu_threads", None)
                model = WhisperModel(target_model, **init_kwargs)
            segments_iter, _info = model.transcribe(
                str(media_path),
                beam_size=beam_size,
                word_timestamps=True,
                vad_filter=True,
            )
            results: List[TranscriptSegment] = []
            for seg in segments_iter:
                words = [
                    WordStamp(word=w.word.strip(), start=float(w.start), end=float(w.end))
                    for w in (seg.words or [])
                    if w.word and w.word.strip()
                ]
                results.append(
                    TranscriptSegment(
                        start=float(seg.start),
                        end=float(seg.end),
                        text=seg.text.strip(),
                        words=words,
                    )
                )
            return results
        finally:
            if model is not None:
                del model
            release_cuda_vram()

    def transcribe(self, media_path: Path) -> List[TranscriptSegment]:
        """Transcribes audio with word timestamps, adapting cleanly across dGPU, iGPU, and CPU-only."""
        model_name, device, compute_type, beam_size, cpu_threads = self._resolve_runtime()
        try:
            return self._run_scoped_whisper(
                media_path=media_path,
                device=device,
                compute_type=compute_type,
                model_name=model_name,
                beam_size=beam_size,
                cpu_threads=cpu_threads,
            )
        except MissingTranscriberDependencyError:
            raise
        except Exception as exc:
            if (
                device == "cuda"
                and compute_type != "float16"
                and "CUBLAS_STATUS_NOT_SUPPORTED" in str(exc)
            ):
                try:
                    return self._run_scoped_whisper(
                        media_path=media_path,
                        device="cuda",
                        compute_type="float16",
                        model_name=model_name,
                        beam_size=beam_size,
                        cpu_threads=cpu_threads,
                    )
                except Exception:
                    pass
            if device == "cpu" and compute_type == "int8":
                raise
            return self._run_scoped_whisper(
                media_path=media_path,
                device="cpu",
                compute_type="int8",
                model_name="small" if model_name == "medium" else model_name,
                beam_size=1,
                cpu_threads=cpu_threads,
            )
