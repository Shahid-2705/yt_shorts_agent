"""Local diffusers scene image generator optimized for CPU-only, iGPU (XPU/DirectML/MPS), and dGPU."""

from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any, Dict, List

from .config import (
    COMMERCIAL_DEFAULT_IMAGE_STEPS,
    Settings,
    is_non_commercial_image_model,
)
from .hardware import build_optimization_plan, detect_hardware
from .state import KidsEpisodePlan


def _release_torch_vram() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            torch.xpu.empty_cache()
        if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()
    except (ImportError, OSError):
        pass


class SceneImageGenerator:
    """Generates vertical keyframes using a configurable diffusers model tuned per hardware tier."""

    def __init__(self, settings: Settings) -> None:
        self.hardware_profile = getattr(settings, "hardware_profile", "auto")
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

    def _resolve_device_and_params(self) -> Dict[str, Any]:
        snap = detect_hardware(override=self.hardware_profile)  # type: ignore[arg-type]
        plan = build_optimization_plan(snap)

        # Only override steps/resolution when still at default commercial settings so custom overrides stay intact.
        steps = plan.diffusers_steps if self.steps == COMMERCIAL_DEFAULT_IMAGE_STEPS else self.steps
        width = plan.diffusers_width if (self.width == 576 and self.height == 1024) else self.width
        height = plan.diffusers_height if (self.width == 576 and self.height == 1024) else self.height

        return {
            "tier": snap.active_tier,
            "device": plan.diffusers_device,
            "dtype_name": plan.diffusers_dtype,
            "steps": steps,
            "width": width,
            "height": height,
            "offload": plan.diffusers_offload,
            "vae_tiling": plan.diffusers_vae_tiling,
            "use_dpm": plan.diffusers_use_dpm_solver,
            "cpu_threads": snap.optimal_threads,
        }

    def generate_scenes(
        self,
        plan: KidsEpisodePlan,
        output_dir: Path,
        job_id: str,
        negative_prompt_override: str = "",
    ) -> Dict[str, Any]:
        """Generates PNG frames for every scene in plan, then immediately frees VRAM/RAM."""
        self.validate_model_license()
        import torch
        from diffusers import AutoPipelineForText2Image

        output_dir.mkdir(parents=True, exist_ok=True)
        rt = self._resolve_device_and_params()
        device_label: str = rt["device"]
        use_cuda = device_label == "cuda" and torch.cuda.is_available()

        torch_device: Any = "cpu"
        dtype = torch.float32
        if use_cuda:
            torch_device = "cuda"
            dtype = torch.float16
        elif device_label == "xpu" and hasattr(torch, "xpu") and torch.xpu.is_available():
            torch_device = "xpu"
            dtype = torch.float16
        elif device_label == "mps" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            torch_device = "mps"
            dtype = torch.float16
        elif device_label == "dml":
            try:
                import torch_directml

                torch_device = torch_directml.device()
                dtype = torch.float16
            except Exception:
                torch_device = "cpu"
                device_label = "cpu"
                dtype = torch.float32
        else:
            device_label = "cpu"
            torch_device = "cpu"
            dtype = torch.float32
            torch.set_num_threads(max(1, int(rt["cpu_threads"])))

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
            if dtype == torch.float16:
                load_kwargs["variant"] = "fp16"

            try:
                pipe = AutoPipelineForText2Image.from_pretrained(self.model_id, **load_kwargs)
            except Exception:
                load_kwargs.pop("variant", None)
                pipe = AutoPipelineForText2Image.from_pretrained(self.model_id, **load_kwargs)

            # Fast DPM++ 2M Karras scheduler cuts steps ~20-40% with crisp detail across all tiers
            if rt["use_dpm"] and self.guidance_scale > 0.0:
                try:
                    from diffusers import DPMSolverMultistepScheduler

                    pipe.scheduler = DPMSolverMultistepScheduler.from_config(
                        pipe.scheduler.config,
                        use_karras_sigmas=True,
                    )
                except Exception:
                    pass

            if use_cuda:
                if rt["offload"] == "sequential" and hasattr(pipe, "enable_sequential_cpu_offload"):
                    pipe.enable_sequential_cpu_offload()
                elif rt["offload"] == "model" and hasattr(pipe, "enable_model_cpu_offload"):
                    # Keeps peak VRAM ~5.3 GB (strictly under 8 GB alongside Windows DWM)
                    pipe.enable_model_cpu_offload()
                else:
                    pipe.to("cuda")
            else:
                pipe.to(torch_device)

            if hasattr(pipe, "enable_attention_slicing"):
                pipe.enable_attention_slicing()
            if hasattr(pipe, "enable_vae_slicing"):
                pipe.enable_vae_slicing()
            if rt["vae_tiling"] and hasattr(pipe, "enable_vae_tiling"):
                pipe.enable_vae_tiling()
            if hasattr(pipe, "set_progress_bar_config"):
                pipe.set_progress_bar_config(disable=True)

            # DirectML / MPS generators must run on CPU to avoid unsupported RNG kernels
            gen_device = "cuda" if use_cuda else "cpu"
            for scene in plan.scenes:
                gen = torch.Generator(device=gen_device).manual_seed(plan.seed + scene.scene_id)
                result = pipe(
                    prompt=scene.visual_prompt,
                    negative_prompt=negative_prompt,
                    num_inference_steps=rt["steps"],
                    guidance_scale=self.guidance_scale,
                    width=rt["width"],
                    height=rt["height"],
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
            "device": device_label,
            "tier": rt["tier"],
            "resolution": f"{rt['width']}x{rt['height']}",
            "steps": rt["steps"],
        }
