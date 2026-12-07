"""Local speech-to-text transcription using faster-whisper with strict VRAM cleanup."""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any, List

from .config import Settings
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
    """Scoped faster-whisper transcriber designed for 8 GB VRAM coexistence with local LLMs."""

    def __init__(self, settings: Settings) -> None:
        self.model_name = settings.whisper_model
        self.device = settings.whisper_device
        self.compute_type = settings.whisper_compute_type

    def _run_scoped_whisper(
        self,
        media_path: Path,
        device: str,
        compute_type: str,
    ) -> List[TranscriptSegment]:
        """Loads WhisperModel in a local scope, transcribes, and frees VRAM before returning."""
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise MissingTranscriberDependencyError(
                "faster-whisper is not installed. Run: pip install --only-binary=:all: faster-whisper"
            ) from exc

        model: Any = None
        try:
            model = WhisperModel(
                self.model_name,
                device=device,
                compute_type=compute_type,
            )
            segments_iter, _info = model.transcribe(
                str(media_path),
                beam_size=5,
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
        """Transcribes audio with word timestamps, falling back to CPU int8 if CUDA fails."""
        try:
            return self._run_scoped_whisper(
                media_path=media_path,
                device=self.device,
                compute_type=self.compute_type,
            )
        except MissingTranscriberDependencyError:
            raise
        except Exception as exc:
            if (
                self.device == "cuda"
                and self.compute_type != "float16"
                and "CUBLAS_STATUS_NOT_SUPPORTED" in str(exc)
            ):
                try:
                    return self._run_scoped_whisper(
                        media_path=media_path,
                        device="cuda",
                        compute_type="float16",
                    )
                except Exception:
                    pass
            if self.device == "cpu" and self.compute_type == "int8":
                raise
            return self._run_scoped_whisper(
                media_path=media_path,
                device="cpu",
                compute_type="int8",
            )
