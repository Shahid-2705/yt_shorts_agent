"""Tests for 3-tier hardware optimization (CPU-only, iGPU, dGPU) and studio hardware API."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from yt_agent.config import Settings
from yt_agent.hardware import (
    SystemHardwareSnapshot,
    build_optimization_plan,
    load_saved_hardware_override,
    save_hardware_override,
)
from yt_agent.video_editor import _codec_args
from yt_agent.web_app import create_app


def _make_snap(
    tier: str,
    *,
    cuda: bool = False,
    xpu: bool = False,
    dml: bool = False,
    vram_total: int = 0,
    encoders: list[str] | None = None,
) -> SystemHardwareSnapshot:
    return SystemHardwareSnapshot(
        detected_tier=tier,  # type: ignore[arg-type]
        active_tier=tier,  # type: ignore[arg-type]
        override="auto",
        cpu_name="Test CPU",
        cpu_threads=16,
        optimal_threads=14,
        ram_total_gb=32.0,
        ram_used_gb=12.0,
        ram_percent=37.5,
        gpu_name="Test GPU",
        gpu_vendor="nvidia" if cuda else ("intel" if tier == "igpu" else "none"),
        gpu_type=tier if tier != "cpu" else "none",
        vram_available=cuda,
        vram_used_mib=1024 if cuda else 0,
        vram_total_mib=vram_total,
        vram_percent=12.5 if cuda else 0.0,
        cuda_available=cuda,
        xpu_available=xpu,
        directml_available=dml,
        mps_available=False,
        available_encoders=encoders or ["libx264"],
    )


def test_optimization_plans_for_cpu_igpu_dgpu():
    cpu_plan = build_optimization_plan(_make_snap("cpu"))
    assert cpu_plan.whisper_device == "cpu"
    assert cpu_plan.whisper_compute_type == "int8"
    assert cpu_plan.whisper_model == "small"
    assert cpu_plan.whisper_beam_size == 1
    assert cpu_plan.diffusers_steps == 12
    assert (cpu_plan.diffusers_width, cpu_plan.diffusers_height) == (384, 640)
    assert cpu_plan.ffmpeg_codec_plan == ["libx264"]
    assert cpu_plan.ffmpeg_x264_preset == "veryfast"

    igpu_plan = build_optimization_plan(
        _make_snap("igpu", dml=True, encoders=["h264_qsv", "h264_mf", "libx264"])
    )
    assert igpu_plan.whisper_device == "cpu"
    assert igpu_plan.diffusers_device == "dml"
    assert igpu_plan.diffusers_steps == 15
    assert (igpu_plan.diffusers_width, igpu_plan.diffusers_height) == (448, 768)
    assert igpu_plan.ffmpeg_codec_plan[0] == "h264_qsv"

    dgpu_8g = build_optimization_plan(
        _make_snap("dgpu", cuda=True, vram_total=8192, encoders=["h264_nvenc", "libx264"])
    )
    assert dgpu_8g.whisper_device == "cuda"
    assert dgpu_8g.diffusers_device == "cuda"
    assert dgpu_8g.diffusers_offload == "model"
    assert dgpu_8g.diffusers_steps == 20
    assert dgpu_8g.ffmpeg_codec_plan[0] == "h264_nvenc"

    dgpu_6g = build_optimization_plan(_make_snap("dgpu", cuda=True, vram_total=6144))
    assert dgpu_6g.diffusers_offload == "sequential"

    dgpu_16g = build_optimization_plan(_make_snap("dgpu", cuda=True, vram_total=16384))
    assert dgpu_16g.diffusers_offload == "none"


def test_ffmpeg_multi_vendor_codec_args():
    for codec in ("h264_nvenc", "h264_qsv", "h264_amf", "h264_mf", "h264_videotoolbox", "libx264"):
        args = _codec_args(codec, x264_preset="veryfast", x264_crf="20")
        assert "-c:v" in args and codec in args


def test_hardware_profile_api_and_persistence(tmp_path: Path):
    profile_file = tmp_path / "hardware_profile.json"
    assert load_saved_hardware_override(profile_file) == "auto"
    save_hardware_override(profile_file, "igpu")
    assert load_saved_hardware_override(profile_file) == "igpu"

    settings = Settings(
        db_path=tmp_path / "agent_state.db",
        output_dir=tmp_path / "rendered",
        quarantine_dir=tmp_path / "quarantine",
    )
    app = create_app(settings=settings, work_dir=Path.cwd(), start_workers=False)
    client = TestClient(app)

    r_get = client.get("/api/hardware")
    assert r_get.status_code == 200
    body = r_get.json()
    assert "hardware" in body and "optimization_plan" in body

    r_post = client.post("/api/hardware/profile", json={"profile": "cpu"})
    assert r_post.status_code == 200
    assert r_post.json()["hardware"]["active_tier"] == "cpu"
    assert r_post.json()["optimization_plan"]["ffmpeg_x264_preset"] == "veryfast"

    r_index = client.get("/")
    assert r_index.status_code == 200
    assert "YT SHORTS STUDIO" in r_index.text
