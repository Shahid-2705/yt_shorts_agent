"""Hardware detection and 3-tier optimization engine (CPU-only, Integrated GPU, Dedicated GPU)."""

from __future__ import annotations

import ctypes
import json
import os
import platform
import subprocess
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

HardwareTier = Literal["cpu", "igpu", "dgpu"]
HardwareOverride = Literal["auto", "cpu", "igpu", "dgpu"]
VALID_HARDWARE_OVERRIDES = ("auto", "cpu", "igpu", "dgpu")


@dataclass
class SystemHardwareSnapshot:
    detected_tier: HardwareTier
    active_tier: HardwareTier
    override: HardwareOverride
    cpu_name: str
    cpu_threads: int
    optimal_threads: int
    ram_total_gb: float
    ram_used_gb: float
    ram_percent: float
    gpu_name: str
    gpu_vendor: str  # nvidia | intel | amd | apple | none
    gpu_type: str  # dgpu | igpu | none
    vram_available: bool
    vram_used_mib: int
    vram_total_mib: int
    vram_percent: float
    cuda_available: bool
    xpu_available: bool
    directml_available: bool
    mps_available: bool
    available_encoders: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class TierOptimizationPlan:
    tier: HardwareTier
    label: str
    # Whisper ASR
    whisper_model: str
    whisper_device: str
    whisper_compute_type: str
    whisper_beam_size: int
    whisper_cpu_threads: int
    # Local LLM
    llm_recommended_model: str
    llm_num_ctx: int
    llm_num_thread: int
    llm_num_gpu: int
    llm_timeout_sec: int
    # Diffusers image generation
    diffusers_device: str
    diffusers_dtype: str  # float16 | bfloat16 | float32
    diffusers_steps: int
    diffusers_width: int
    diffusers_height: int
    diffusers_offload: str  # none | model | sequential
    diffusers_vae_tiling: bool
    diffusers_use_dpm_solver: bool
    # FFmpeg video encoding
    ffmpeg_codec_plan: List[str]
    ffmpeg_x264_preset: str
    ffmpeg_x264_crf: str
    # Summary note for UI / doctor
    notes: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _get_ram_info_gb() -> Tuple[float, float, float]:
    """Returns (total_gb, used_gb, percent) without requiring psutil."""
    try:
        if os.name == "nt":
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                total = stat.ullTotalPhys / (1024 ** 3)
                used = (stat.ullTotalPhys - stat.ullAvailPhys) / (1024 ** 3)
                pct = round((used / total) * 100.0, 1) if total > 0 else 0.0
                return round(total, 1), round(used, 1), pct
        else:
            meminfo = Path("/proc/meminfo")
            if meminfo.exists():
                vals: Dict[str, int] = {}
                for line in meminfo.read_text(encoding="utf-8").splitlines():
                    parts = line.split(":")
                    if len(parts) == 2:
                        num = parts[1].strip().split()[0]
                        if num.isdigit():
                            vals[parts[0]] = int(num)
                if "MemTotal" in vals:
                    total = vals["MemTotal"] / (1024 ** 2)
                    avail = vals.get("MemAvailable", vals.get("MemFree", 0)) / (1024 ** 2)
                    used = max(0.0, total - avail)
                    pct = round((used / total) * 100.0, 1) if total > 0 else 0.0
                    return round(total, 1), round(used, 1), pct
    except Exception:
        pass
    return 0.0, 0.0, 0.0


def query_nvidia_smi() -> Dict[str, Any]:
    """Queries live NVIDIA GPU name and VRAM telemetry via nvidia-smi."""
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=3,
        )
        if proc.returncode != 0:
            return {"available": False, "name": "", "used_mib": 0, "total_mib": 0, "percent": 0.0}
        lines = proc.stdout.decode("utf-8", errors="replace").strip().splitlines()
        if not lines:
            return {"available": False, "name": "", "used_mib": 0, "total_mib": 0, "percent": 0.0}
        parts = [p.strip() for p in lines[0].split(",")]
        name = parts[0]
        used = int(float(parts[1]))
        total = int(float(parts[2]))
        pct = round((used / total) * 100.0, 1) if total > 0 else 0.0
        return {"available": True, "name": name, "used_mib": used, "total_mib": total, "percent": pct}
    except Exception:
        return {"available": False, "name": "", "used_mib": 0, "total_mib": 0, "percent": 0.0}


@lru_cache(maxsize=1)
def _detect_windows_gpu_adapters() -> List[str]:
    """Lists GPU adapter names on Windows via PowerShell CIM (cached once per process)."""
    if os.name != "nt":
        return []
    try:
        proc = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "(Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name) -join '|'",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=4,
        )
        if proc.returncode != 0:
            return []
        raw = proc.stdout.decode("utf-8", errors="replace").strip()
        return [a.strip() for a in raw.split("|") if a.strip()]
    except Exception:
        return []


def _classify_gpu_adapters(adapters: List[str]) -> Tuple[str, str, str]:
    """Returns (name, vendor, gpu_type) from a list of adapter names."""
    discrete_hints = ("rtx", "gtx", "geforce", "quadro", "tesla", "rx ", "radeon rx", "arc a", "arc b")
    igpu_hints = ("uhd", "iris", "hd graphics", "radeon(tm) graphics", "radeon graphics", "vega", "apple", "arc graphics")

    # Prefer discrete GPU if present
    for name in adapters:
        low = name.lower()
        if any(h in low for h in discrete_hints):
            vendor = "nvidia" if "nvidia" in low or "rtx" in low or "gtx" in low else (
                "amd" if "amd" in low or "radeon" in low else "intel"
            )
            return name, vendor, "dgpu"

    for name in adapters:
        low = name.lower()
        if any(h in low for h in igpu_hints) or "intel" in low or "amd" in low:
            vendor = "intel" if "intel" in low else ("amd" if "amd" in low or "radeon" in low else "apple")
            return name, vendor, "igpu"

    return "", "none", "none"


def _probe_torch_backends() -> Tuple[bool, bool, bool, bool]:
    """Returns (cuda, xpu, directml, mps) without crashing if torch/dml is missing."""
    cuda = False
    xpu = False
    directml = False
    mps = False
    try:
        import torch

        cuda = bool(torch.cuda.is_available())
        xpu = bool(hasattr(torch, "xpu") and torch.xpu.is_available())
        mps = bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
    except Exception:
        pass
    try:
        import torch_directml  # noqa: F401

        directml = True
    except Exception:
        pass
    return cuda, xpu, directml, mps


@lru_cache(maxsize=4)
def probe_ffmpeg_hw_encoders(ffmpeg_bin: str = "") -> List[str]:
    """Checks which hardware H.264 encoders are compiled into the active FFmpeg binary."""
    if not ffmpeg_bin:
        return ["libx264"]
    try:
        proc = subprocess.run(
            [ffmpeg_bin, "-hide_banner", "-encoders"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        if proc.returncode != 0:
            return ["libx264"]
        out = proc.stdout.decode("utf-8", errors="replace")
        found: List[str] = []
        for enc in ("h264_nvenc", "h264_qsv", "h264_amf", "h264_videotoolbox", "h264_mf", "libx264"):
            if enc in out:
                found.append(enc)
        return found or ["libx264"]
    except Exception:
        return ["libx264"]


def load_saved_hardware_override(profile_file: Optional[Path] = None) -> HardwareOverride:
    """Loads persisted hardware override from env or data/hardware_profile.json."""
    env_val = (os.getenv("HARDWARE_PROFILE") or "").strip().lower()
    if env_val in VALID_HARDWARE_OVERRIDES:
        return env_val  # type: ignore[return-value]
    if profile_file and profile_file.exists():
        try:
            data = json.loads(profile_file.read_text(encoding="utf-8"))
            val = str(data.get("profile", "auto")).strip().lower()
            if val in VALID_HARDWARE_OVERRIDES:
                return val  # type: ignore[return-value]
        except Exception:
            pass
    return "auto"


def save_hardware_override(profile_file: Path, override: str) -> HardwareOverride:
    norm = (override or "auto").strip().lower()
    if norm not in VALID_HARDWARE_OVERRIDES:
        raise ValueError(f"Invalid hardware profile '{override}'. Must be one of {VALID_HARDWARE_OVERRIDES}.")
    profile_file.parent.mkdir(parents=True, exist_ok=True)
    profile_file.write_text(json.dumps({"profile": norm}, indent=2), encoding="utf-8")
    return norm  # type: ignore[return-value]


def detect_hardware(
    override: HardwareOverride = "auto",
    ffmpeg_bin: str = "",
) -> SystemHardwareSnapshot:
    """Probes CPU, RAM, NVIDIA/Intel/AMD/Apple GPUs, and FFmpeg encoders."""
    cpu_threads = max(1, os.cpu_count() or 4)
    # Leave 2 threads free for OS/DWM/UI responsiveness on >=6 thread machines
    optimal_threads = max(1, cpu_threads - 2) if cpu_threads >= 6 else max(1, cpu_threads - 1)
    cpu_name = platform.processor() or platform.machine() or "CPU"
    ram_total, ram_used, ram_pct = _get_ram_info_gb()

    nv = query_nvidia_smi()
    cuda_ok, xpu_ok, dml_ok, mps_ok = _probe_torch_backends()
    encoders = probe_ffmpeg_hw_encoders(ffmpeg_bin)

    gpu_name = ""
    gpu_vendor = "none"
    gpu_type = "none"
    vram_avail = False
    vram_used = 0
    vram_total = 0
    vram_pct = 0.0

    if nv.get("available"):
        gpu_name = str(nv["name"])
        gpu_vendor = "nvidia"
        gpu_type = "dgpu"
        vram_avail = True
        vram_used = int(nv["used_mib"])
        vram_total = int(nv["total_mib"])
        vram_pct = float(nv["percent"])
    elif cuda_ok:
        try:
            import torch

            gpu_name = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            vram_total = int(props.total_memory // (1024 * 1024))
            vram_avail = True
        except Exception:
            gpu_name = "CUDA GPU"
        gpu_vendor = "nvidia"
        gpu_type = "dgpu"
    elif mps_ok:
        gpu_name = "Apple Silicon GPU (MPS)"
        gpu_vendor = "apple"
        gpu_type = "igpu"
    else:
        adapters = _detect_windows_gpu_adapters()
        a_name, a_vendor, a_type = _classify_gpu_adapters(adapters)
        if a_name:
            gpu_name, gpu_vendor, gpu_type = a_name, a_vendor, a_type
        elif xpu_ok:
            gpu_name, gpu_vendor, gpu_type = "Intel Arc / XPU Graphics", "intel", "igpu"
        elif dml_ok:
            gpu_name, gpu_vendor, gpu_type = "DirectML GPU", "intel", "igpu"

    if gpu_type == "dgpu":
        detected_tier: HardwareTier = "dgpu"
    elif gpu_type == "igpu":
        detected_tier = "igpu"
    else:
        detected_tier = "cpu"

    active_tier: HardwareTier = detected_tier if override == "auto" else override  # type: ignore[assignment]

    return SystemHardwareSnapshot(
        detected_tier=detected_tier,
        active_tier=active_tier,
        override=override,
        cpu_name=cpu_name,
        cpu_threads=cpu_threads,
        optimal_threads=optimal_threads,
        ram_total_gb=ram_total,
        ram_used_gb=ram_used,
        ram_percent=ram_pct,
        gpu_name=gpu_name or "CPU-Only (No GPU Detected)",
        gpu_vendor=gpu_vendor,
        gpu_type=gpu_type,
        vram_available=vram_avail,
        vram_used_mib=vram_used,
        vram_total_mib=vram_total,
        vram_percent=vram_pct,
        cuda_available=cuda_ok,
        xpu_available=xpu_ok,
        directml_available=dml_ok,
        mps_available=mps_ok,
        available_encoders=encoders,
    )


def build_optimization_plan(snapshot: SystemHardwareSnapshot) -> TierOptimizationPlan:
    """Computes tailored model, precision, threading, and encoder settings for the active tier."""
    tier = snapshot.active_tier
    avail_enc = set(snapshot.available_encoders or ["libx264"])

    if tier == "cpu":
        return TierOptimizationPlan(
            tier="cpu",
            label="CPU-Only Optimized",
            whisper_model="small",
            whisper_device="cpu",
            whisper_compute_type="int8",
            whisper_beam_size=1,
            whisper_cpu_threads=snapshot.optimal_threads,
            llm_recommended_model="qwen2.5:3b-instruct",
            llm_num_ctx=2048,
            llm_num_thread=snapshot.optimal_threads,
            llm_num_gpu=0,
            llm_timeout_sec=240,
            diffusers_device="cpu",
            diffusers_dtype="float32",
            diffusers_steps=12,
            diffusers_width=384,
            diffusers_height=640,
            diffusers_offload="none",
            diffusers_vae_tiling=True,
            diffusers_use_dpm_solver=True,
            ffmpeg_codec_plan=["libx264"],
            ffmpeg_x264_preset="veryfast",
            ffmpeg_x264_crf="20",
            notes="INT8 Whisper small (beam=1), 3B LLM ctx=2048, DPM++ 12-step 384x640 diffusion, x264 veryfast.",
        )

    if tier == "igpu":
        # Choose best available iGPU diffusion backend
        if snapshot.xpu_available:
            diff_dev, diff_dtype = "xpu", "float16"
        elif snapshot.mps_available:
            diff_dev, diff_dtype = "mps", "float16"
        elif snapshot.directml_available:
            diff_dev, diff_dtype = "dml", "float16"
        else:
            diff_dev, diff_dtype = "cpu", "float32"

        preferred_igpu_enc = ["h264_qsv", "h264_amf", "h264_videotoolbox", "h264_mf", "libx264"]
        codec_plan = [c for c in preferred_igpu_enc if c in avail_enc] or ["libx264"]
        if "libx264" not in codec_plan:
            codec_plan.append("libx264")

        return TierOptimizationPlan(
            tier="igpu",
            label="Integrated GPU (iGPU) Hybrid",
            whisper_model="small",
            whisper_device="cpu",
            whisper_compute_type="int8",
            whisper_beam_size=2,
            whisper_cpu_threads=snapshot.optimal_threads,
            llm_recommended_model="qwen2.5:3b-instruct",
            llm_num_ctx=3072,
            llm_num_thread=snapshot.optimal_threads,
            llm_num_gpu=1,
            llm_timeout_sec=180,
            diffusers_device=diff_dev,
            diffusers_dtype=diff_dtype,
            diffusers_steps=15,
            diffusers_width=448,
            diffusers_height=768,
            diffusers_offload="none",
            diffusers_vae_tiling=True,
            diffusers_use_dpm_solver=True,
            ffmpeg_codec_plan=codec_plan,
            ffmpeg_x264_preset="faster",
            ffmpeg_x264_crf="19",
            notes=f"CPU INT8 Whisper small, QSV/AMF/MF HW video encode ({codec_plan[0]}), DPM++ 15-step 448x768 ({diff_dev}).",
        )

    # tier == "dgpu"
    vram_mib = snapshot.vram_total_mib
    if vram_mib > 0 and vram_mib <= 6400:
        offload = "sequential"
        vae_tiling = True
        whisper_compute = "int8_float16"
        w_model = "small"
    elif vram_mib >= 12000:
        offload = "none"
        vae_tiling = False
        whisper_compute = "float16"
        w_model = "medium"
    else:
        # 8 GB sweet spot (e.g. RTX 5060 8 GB)
        offload = "model"
        vae_tiling = True
        whisper_compute = "int8_float16"
        w_model = "medium"

    preferred_dgpu_enc = ["h264_nvenc", "h264_amf", "h264_qsv", "libx264"]
    codec_plan = [c for c in preferred_dgpu_enc if c in avail_enc] or ["libx264"]
    if "libx264" not in codec_plan:
        codec_plan.append("libx264")

    return TierOptimizationPlan(
        tier="dgpu",
        label="Dedicated GPU (CUDA / NVENC)",
        whisper_model=w_model,
        whisper_device="cuda" if snapshot.cuda_available else "cpu",
        whisper_compute_type=whisper_compute if snapshot.cuda_available else "int8",
        whisper_beam_size=5 if snapshot.cuda_available else 2,
        whisper_cpu_threads=snapshot.optimal_threads,
        llm_recommended_model="qwen2.5:7b-instruct",
        llm_num_ctx=4096,
        llm_num_thread=snapshot.optimal_threads,
        llm_num_gpu=-1,
        llm_timeout_sec=120,
        diffusers_device="cuda" if snapshot.cuda_available else "cpu",
        diffusers_dtype="float16" if snapshot.cuda_available else "float32",
        diffusers_steps=20,
        diffusers_width=576,
        diffusers_height=1024,
        diffusers_offload=offload,
        diffusers_vae_tiling=vae_tiling,
        diffusers_use_dpm_solver=True,
        ffmpeg_codec_plan=codec_plan,
        ffmpeg_x264_preset="medium",
        ffmpeg_x264_crf="18",
        notes=f"CUDA {whisper_compute} Whisper {w_model}, FP16 DPM++ 20-step 576x1024 (offload={offload}), {codec_plan[0]}.",
    )
