"""Local diffusers scene image generator with commercial-safe guardrails and 8 GB VRAM lifecycle."""

from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any, Dict, List

from .config import Settings, is_non_commercial_image_model
from .state import KidsEpisodePlan


def _release_torch_vram() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
    except (ImportError, OSError):
        pass


class SceneImageGenerator:
    """Generates vertical 576x1024 keyframes using a configurable diffusers model (e.g. segmind/SSD-1B)."""

    def __init__(self, settings: Settings) -> None:
        self.commercial_safe_mode = settings.commercial_safe_mode
        self.model_id = settings.sdxl_model_id
        self.steps = settings.sdxl_steps
        self.guidance_scale = settings.sdxl_guidance_scale
        self.width = settings.sdxl_width
        self.height = settings.sdxl_height
        self.bible_path = settings.character_bible_path

    def validate_model_license(self) -> None:
        """Blocks non-commercial weights when COMMERCIAL_SAFE_MODE=true and prints notices."""
        if is_non_commercial_image_model(self.model_id):
            if self.commercial_safe_mode:
                raise ValueError(
                    f"Blocked non-commercial image model '{self.model_id}' because "
                    "COMMERCIAL_SAFE_MODE=true. Configure a commercially permissive model "
                    "(e.g. IMAGE_MODEL_ID=segmind/SSD-1B or "
                    "stabilityai/stable-diffusion-xl-base-1.0), or set "
                    "COMMERCIAL_SAFE_MODE=false for non-commercial local testing only."
                )
            print(
                f"[NOTICE] Non-commercial image model '{self.model_id}' active "
                "(COMMERCIAL_SAFE_MODE=false) — for personal/non-commercial local testing only."
            )
        elif not self.commercial_safe_mode:
            print(
                f"[NOTICE] COMMERCIAL_SAFE_MODE=false with model '{self.model_id}' "
                "— verify upstream model license before commercial use."
            )

    def generate_scenes(
        self,
        plan: KidsEpisodePlan,
        output_dir: Path,
        job_id: str,
        negative_prompt_override: str = "",
    ) -> Dict[str, Any]:
        """Generates PNG frames for every scene in plan, then immediately frees VRAM."""
        self.validate_model_license()
        import torch
        from diffusers import AutoPipelineForText2Image

        output_dir.mkdir(parents=True, exist_ok=True)
        use_cuda = torch.cuda.is_available()
        dtype = torch.float16 if use_cuda else torch.float32
        device = "cuda" if use_cuda else "cpu"

        negative_prompt = (
            negative_prompt_override.strip()
            or "text, watermark, logo, signature, scary, horror, violence, blood, distorted faces, extra limbs, blurry"
        )
        if not negative_prompt_override.strip() and self.bible_path.exists():
            import json

            try:
                bible = json.loads(self.bible_path.read_text(encoding="utf-8"))
                negative_prompt = str(bible.get("negative_prompt", negative_prompt))
            except Exception:
                pass

        pipe: Any = None
        t0 = time.perf_counter()
        peak_vram_mb = 0.0
        generated_paths: List[Path] = []

        try:
            if use_cuda:
                torch.cuda.reset_peak_memory_stats()

            load_kwargs: Dict[str, Any] = {"torch_dtype": dtype}
            if use_cuda:
                load_kwargs["variant"] = "fp16"

            try:
                pipe = AutoPipelineForText2Image.from_pretrained(self.model_id, **load_kwargs)
            except Exception:
                load_kwargs.pop("variant", None)
                pipe = AutoPipelineForText2Image.from_pretrained(self.model_id, **load_kwargs)

            if use_cuda and hasattr(pipe, "enable_model_cpu_offload"):
                # Keeps peak VRAM ~5.3 GB (strictly under 8 GB alongside Windows DWM)
                pipe.enable_model_cpu_offload()
            else:
                pipe.to(device)
            if hasattr(pipe, "enable_attention_slicing"):
                pipe.enable_attention_slicing()
            if hasattr(pipe, "enable_vae_slicing"):
                pipe.enable_vae_slicing()
            if hasattr(pipe, "set_progress_bar_config"):
                pipe.set_progress_bar_config(disable=True)

            for scene in plan.scenes:
                gen = torch.Generator(device=device).manual_seed(plan.seed + scene.scene_id)
                result = pipe(
                    prompt=scene.visual_prompt,
                    negative_prompt=negative_prompt,
                    num_inference_steps=self.steps,
                    guidance_scale=self.guidance_scale,
                    width=self.width,
                    height=self.height,
                    generator=gen,
                )
                img = result.images[0]
                out_png = output_dir / f"{job_id}_scene_{scene.scene_id}.png"
                img.save(str(out_png), format="PNG")
                scene.image_path = out_png
                generated_paths.append(out_png)
                del gen

            if use_cuda:
                peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)

        finally:
            if pipe is not None:
                del pipe
            _release_torch_vram()

        elapsed_sec = round(time.perf_counter() - t0, 2)
        return {
            "count": len(generated_paths),
            "elapsed_sec": elapsed_sec,
            "peak_vram_mb": peak_vram_mb,
            "device": device,
        }
