"""Local FastAPI Studio Dashboard, Single-GPU FIFO Queue, and Autopilot Scheduler."""

from __future__ import annotations

import importlib.util
import json
import os
import queue
import re
import subprocess
import sys
import threading
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .analytics_store import AnalyticsStore
from .analytics_sync import YouTubeAnalyticsSync
from .config import Settings
from .hardware import (
    HardwareOverride,
    build_optimization_plan,
    detect_hardware,
    save_hardware_override,
)
from .llm_client import LocalLLMClient
from .tts_engine import resolve_piper_bin
from .video_editor import resolve_ffmpeg_bin, resolve_ffprobe_bin

ActionType = Literal["sync_analytics", "kids", "comedy", "clip_streamer", "run_all"]
VALID_PROFILES = ("streamers", "comedy", "kids")
TIME_RE = re.compile(r"^(?:[01]\d|2[0-3]):[0-5]\d$")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_utc_offset(offset_str: str) -> timezone:
    sign = -1 if offset_str.startswith("-") else 1
    clean = offset_str.lstrip("+-")
    hh, mm = clean.split(":")
    return timezone(sign * timedelta(hours=int(hh), minutes=int(mm)))


def _resolve_safe_media_path(base_dir: Path, filename: str) -> Path:
    """Strictly validates single-level filenames inside base_dir (blocks path traversal)."""
    if (
        not filename
        or "\x00" in filename
        or "/" in filename
        or "\\" in filename
        or ".." in filename
        or Path(filename).name != filename
    ):
        raise HTTPException(status_code=400, detail="Invalid media filename.")

    resolved_base = base_dir.resolve()
    target = (resolved_base / filename).resolve()
    if not target.is_relative_to(resolved_base) or target.parent != resolved_base:
        raise HTTPException(status_code=400, detail="Path traversal blocked.")
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="Media file not found.")
    return target


def _query_nvidia_smi() -> Dict[str, Any]:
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
            return {"available": False, "name": "Unknown GPU", "used_mib": 0, "total_mib": 0, "percent": 0.0}
        first_line = proc.stdout.decode("utf-8", errors="replace").strip().splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        name = parts[0]
        used = int(float(parts[1]))
        total = int(float(parts[2]))
        pct = round((used / total) * 100.0, 1) if total > 0 else 0.0
        return {"available": True, "name": name, "used_mib": used, "total_mib": total, "percent": pct}
    except Exception:
        return {"available": False, "name": "Unavailable", "used_mib": 0, "total_mib": 0, "percent": 0.0}


class RunRequest(BaseModel):
    action: ActionType
    profile: str = ""
    streamer: str = ""
    genre: Literal["auto", "story", "fun_fact"] = "auto"
    count: int = Field(default=3, ge=1, le=10)
    dry_run: bool = False


class HardwareProfileRequest(BaseModel):
    profile: HardwareOverride = "auto"


class AutopilotConfig(BaseModel):
    enabled: bool = False
    daily_times_local: List[str] = Field(default_factory=lambda: ["09:00", "18:00"])
    profiles: List[str] = Field(default_factory=lambda: ["streamers", "comedy", "kids"])
    sync_analytics_first: bool = True
    dry_run: bool = False
    streamer_clip_count: int = Field(default=3, ge=1, le=10)
    last_triggered_slots: Dict[str, str] = Field(default_factory=dict)


@dataclass
class TaskRecord:
    task_id: str
    action: str
    profile: str
    dry_run: bool
    commands: List[List[str]]
    status: str = "queued"
    created_at_utc: str = field(default_factory=_utc_now_iso)
    started_at_utc: Optional[str] = None
    finished_at_utc: Optional[str] = None
    return_code: Optional[int] = None
    logs: List[str] = field(default_factory=list)
    summary: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "action": self.action,
            "profile": self.profile,
            "dry_run": self.dry_run,
            "status": self.status,
            "created_at_utc": self.created_at_utc,
            "started_at_utc": self.started_at_utc,
            "finished_at_utc": self.finished_at_utc,
            "return_code": self.return_code,
            "summary": self.summary,
            "log_count": len(self.logs),
        }


def build_commands_for_action(
    action: str,
    profile: str = "",
    streamer: str = "",
    genre: str = "auto",
    count: int = 3,
    dry_run: bool = False,
    profiles_list: Optional[List[str]] = None,
    sync_analytics_first: bool = True,
    env_file: Optional[str] = None,
) -> List[List[str]]:
    """Builds isolated `python main.py ...` commands for single-GPU sequential execution."""
    base = [sys.executable, "-u", "main.py"]
    if env_file:
        base.extend(["--env", env_file])

    if action == "sync_analytics":
        prof = profile if profile in VALID_PROFILES else "streamers"
        return [[*base, "sync-analytics", "--profile", prof]]

    if action == "kids":
        cmd = [*base, "generate", "--genre", genre, "--profile", "kids"]
        if dry_run:
            cmd.append("--dry-run")
        return [cmd]

    if action == "comedy":
        cmd = [*base, "generate-comedy", "--profile", "comedy"]
        if dry_run:
            cmd.append("--dry-run")
        return [cmd]

    if action == "clip_streamer":
        cmd = [*base, "clip-streamer", "--profile", "streamers"]
        if streamer.strip():
            cmd.extend(["--streamer", streamer.strip(), "--count", "1"])
        else:
            cmd.extend(["--count", str(max(1, int(count)))])
        if dry_run:
            cmd.append("--dry-run")
        return [cmd]

    if action == "run_all":
        selected = [p for p in (profiles_list or ["streamers", "comedy", "kids"]) if p in VALID_PROFILES]
        if not selected:
            selected = ["streamers", "comedy", "kids"]
        cmds: List[List[str]] = []
        if sync_analytics_first:
            for prof in selected:
                cmds.append([*base, "sync-analytics", "--profile", prof])
        for prof in selected:
            if prof == "streamers":
                c = [*base, "clip-streamer", "--profile", "streamers", "--count", str(max(1, int(count)))]
                if dry_run:
                    c.append("--dry-run")
                cmds.append(c)
            elif prof == "comedy":
                c = [*base, "generate-comedy", "--profile", "comedy"]
                if dry_run:
                    c.append("--dry-run")
                cmds.append(c)
            elif prof == "kids":
                c = [*base, "generate", "--genre", genre, "--profile", "kids"]
                if dry_run:
                    c.append("--dry-run")
                cmds.append(c)
        return cmds

    raise ValueError(f"Unsupported action: {action}")


class SingleGPUJobQueue:
    """Single-worker FIFO queue guaranteeing only one GPU subprocess runs at a time."""

    def __init__(self, work_dir: Path, settings: Optional[Settings] = None) -> None:
        self.work_dir = work_dir
        self.settings = settings
        self._queue: queue.Queue[Optional[str]] = queue.Queue()
        self._gpu_lock = threading.Lock()
        self._tasks_lock = threading.Lock()
        self._tasks: Dict[str, TaskRecord] = {}
        self._order: List[str] = []
        self._stop_event = threading.Event()
        self._worker: Optional[threading.Thread] = None

    def start(self) -> None:
        if self._worker and self._worker.is_alive():
            return
        self._stop_event.clear()
        self._worker = threading.Thread(target=self._run_loop, name="gpu-fifo-worker", daemon=True)
        self._worker.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._queue.put(None)
        if self._worker and self._worker.is_alive():
            self._worker.join(timeout=2.0)

    def enqueue(
        self,
        action: str,
        profile: str,
        dry_run: bool,
        commands: List[List[str]],
        summary: str = "",
    ) -> TaskRecord:
        task_id = f"task_{uuid.uuid4().hex[:8]}"
        rec = TaskRecord(
            task_id=task_id,
            action=action,
            profile=profile,
            dry_run=dry_run,
            commands=commands,
            summary=summary or action,
        )
        with self._tasks_lock:
            self._tasks[task_id] = rec
            self._order.insert(0, task_id)
            if len(self._order) > 100:
                stale_id = self._order.pop()
                self._tasks.pop(stale_id, None)
        self._queue.put(task_id)
        return rec

    def list_tasks(self) -> List[Dict[str, Any]]:
        with self._tasks_lock:
            return [self._tasks[tid].to_dict() for tid in self._order if tid in self._tasks]

    def get_task_logs(self, task_id: str) -> Optional[Dict[str, Any]]:
        with self._tasks_lock:
            rec = self._tasks.get(task_id)
            if rec is None:
                return None
            return {
                "task_id": rec.task_id,
                "status": rec.status,
                "return_code": rec.return_code,
                "logs": list(rec.logs),
            }

    def _append_log(self, rec: TaskRecord, line: str) -> None:
        with self._tasks_lock:
            rec.logs.append(line.rstrip("\r\n"))
            if len(rec.logs) > 2000:
                rec.logs = rec.logs[-2000:]

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            task_id = self._queue.get()
            if task_id is None:
                break
            with self._tasks_lock:
                rec = self._tasks.get(task_id)
            if rec is None:
                continue

            with self._gpu_lock:
                with self._tasks_lock:
                    rec.status = "running"
                    rec.started_at_utc = _utc_now_iso()

                env = os.environ.copy()
                env["PYTHONUNBUFFERED"] = "1"
                env["PYTHONIOENCODING"] = "utf-8"
                if self.settings is not None:
                    env["HARDWARE_PROFILE"] = getattr(self.settings, "hardware_profile", "auto")

                final_rc = 0
                for idx, cmd in enumerate(rec.commands, start=1):
                    self._append_log(rec, f"[{idx}/{len(rec.commands)}] $ {' '.join(cmd)}")
                    try:
                        proc = subprocess.Popen(
                            cmd,
                            cwd=str(self.work_dir),
                            stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT,
                            text=True,
                            encoding="utf-8",
                            errors="replace",
                            env=env,
                        )
                        assert proc.stdout is not None
                        for raw_line in proc.stdout:
                            self._append_log(rec, raw_line)
                        rc = proc.wait()
                        if rc != 0:
                            final_rc = rc
                            self._append_log(rec, f"[ERROR] Step {idx} exited with code {rc}")
                            # Keep going across run_all steps if analytics sync fails, abort single-action
                            if rec.action != "run_all":
                                break
                    except Exception as exc:
                        final_rc = 1
                        self._append_log(rec, f"[ERROR] Failed to execute command: {exc}")
                        if rec.action != "run_all":
                            break

                with self._tasks_lock:
                    rec.return_code = final_rc
                    rec.finished_at_utc = _utc_now_iso()
                    rec.status = "completed" if final_rc == 0 else "failed"


class AutopilotScheduler:
    """Persists autopilot config and triggers daily local-time schedules without duplicates."""

    def __init__(
        self,
        config_path: Path,
        settings: Settings,
        job_queue: SingleGPUJobQueue,
        poll_interval_sec: float = 30.0,
    ) -> None:
        self.config_path = config_path
        self.settings = settings
        self.job_queue = job_queue
        self.poll_interval_sec = poll_interval_sec
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def load_config(self) -> AutopilotConfig:
        with self._lock:
            if not self.config_path.exists():
                return AutopilotConfig()
            try:
                raw = json.loads(self.config_path.read_text(encoding="utf-8"))
                return AutopilotConfig(**raw)
            except Exception:
                return AutopilotConfig()

    def save_config(self, cfg: AutopilotConfig) -> AutopilotConfig:
        clean_times = sorted({t.strip() for t in cfg.daily_times_local if TIME_RE.match(t.strip())})
        clean_profiles = [p for p in cfg.profiles if p in VALID_PROFILES]
        existing = self.load_config()
        merged = AutopilotConfig(
            enabled=cfg.enabled,
            daily_times_local=clean_times or ["09:00"],
            profiles=clean_profiles or ["streamers", "comedy", "kids"],
            sync_analytics_first=cfg.sync_analytics_first,
            dry_run=cfg.dry_run,
            streamer_clip_count=max(1, min(10, int(cfg.streamer_clip_count))),
            last_triggered_slots=cfg.last_triggered_slots or existing.last_triggered_slots,
        )
        with self._lock:
            self.config_path.parent.mkdir(parents=True, exist_ok=True)
            self.config_path.write_text(merged.model_dump_json(indent=2), encoding="utf-8")
        return merged

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, name="autopilot-scheduler", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def check_and_trigger(self, now_utc: Optional[datetime] = None) -> Optional[str]:
        cfg = self.load_config()
        if not cfg.enabled:
            return None

        tz = _parse_utc_offset(self.settings.schedule_timezone_offset)
        now_local = (now_utc or datetime.now(timezone.utc)).astimezone(tz)
        date_str = now_local.strftime("%Y-%m-%d")
        hhmm = now_local.strftime("%H:%M")

        if hhmm not in cfg.daily_times_local:
            return None

        if cfg.last_triggered_slots.get(hhmm) == date_str:
            return None

        # Persist slot lock first to guarantee no duplicate trigger in same date+slot
        cfg.last_triggered_slots[hhmm] = date_str
        self.save_config(cfg)

        cmds = build_commands_for_action(
            action="run_all",
            count=cfg.streamer_clip_count,
            dry_run=cfg.dry_run,
            profiles_list=cfg.profiles,
            sync_analytics_first=cfg.sync_analytics_first,
        )
        rec = self.job_queue.enqueue(
            action="run_all",
            profile=",".join(cfg.profiles),
            dry_run=cfg.dry_run,
            commands=cmds,
            summary=f"Autopilot {hhmm} ({', '.join(cfg.profiles)})",
        )
        return rec.task_id

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.check_and_trigger()
            except Exception:
                pass
            self._stop_event.wait(self.poll_interval_sec)


def create_app(
    settings: Optional[Settings] = None,
    work_dir: Optional[Path] = None,
    start_workers: bool = True,
) -> FastAPI:
    cfg = settings or Settings.from_env()
    cfg.ensure_dirs()
    root_dir = (work_dir or Path.cwd()).resolve()
    dashboard_dir = root_dir / "dashboard"
    store = AnalyticsStore(cfg.db_path)
    job_queue = SingleGPUJobQueue(work_dir=root_dir, settings=cfg)
    hw_profile_file = cfg.db_path.parent / "hardware_profile.json"
    autopilot = AutopilotScheduler(
        config_path=cfg.db_path.parent / "autopilot_config.json",
        settings=cfg,
        job_queue=job_queue,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if start_workers:
            job_queue.start()
            autopilot.start()
        yield
        autopilot.stop()
        job_queue.stop()

    app = FastAPI(
        title="YT Shorts Local Studio",
        version="2.0.0",
        lifespan=lifespan,
    )
    app.state.settings = cfg
    app.state.store = store
    app.state.job_queue = job_queue
    app.state.autopilot = autopilot

    if dashboard_dir.exists():
        app.mount("/static", StaticFiles(directory=str(dashboard_dir)), name="static")

    @app.get("/")
    def index():
        index_file = dashboard_dir / "index.html"
        if not index_file.exists():
            raise HTTPException(status_code=404, detail="dashboard/index.html not found")
        return FileResponse(index_file, media_type="text/html")

    @app.get("/api/status")
    def api_status():
        try:
            ff_path = resolve_ffmpeg_bin(cfg.ffmpeg_bin)
            ffmpeg_ok = True
        except RuntimeError:
            ff_path = ""
            ffmpeg_ok = False
        fp_path = resolve_ffprobe_bin(cfg.ffprobe_bin)

        ollama_ok = LocalLLMClient(cfg).health_check()
        piper_exe = resolve_piper_bin(cfg.piper_bin)
        piper_model_exists = Path(cfg.piper_model_path).exists()

        hw_snap = detect_hardware(
            override=getattr(cfg, "hardware_profile", "auto"),  # type: ignore[arg-type]
            ffmpeg_bin=ff_path if ffmpeg_ok else "",
        )
        hw_plan = build_optimization_plan(hw_snap)
        gpu_vram = {
            "available": hw_snap.vram_available,
            "name": hw_snap.gpu_name,
            "used_mib": hw_snap.vram_used_mib,
            "total_mib": hw_snap.vram_total_mib,
            "percent": hw_snap.vram_percent,
        }
        whisper_ok = importlib.util.find_spec("faster_whisper") is not None
        cuda_available = hw_snap.cuda_available
        gpu_name = hw_snap.gpu_name if cuda_available else ""
        diffusers_ok = (
            importlib.util.find_spec("diffusers") is not None
            and importlib.util.find_spec("accelerate") is not None
        )
        ytdlp_ok = importlib.util.find_spec("yt_dlp") is not None

        oauth_profiles: Dict[str, bool] = {}
        if cfg.profiles_path.exists():
            try:
                pdata = json.loads(cfg.profiles_path.read_text(encoding="utf-8")).get("profiles", {})
                for pname, pinfo in pdata.items():
                    tpath = Path(str(pinfo.get("token_path", "")))
                    oauth_profiles[pname] = tpath.exists() if str(tpath) else False
            except Exception:
                pass

        return {
            "timezone_offset": cfg.schedule_timezone_offset,
            "gpu_vram": gpu_vram,
            "hardware": hw_snap.to_dict(),
            "optimization_plan": hw_plan.to_dict(),
            "services": {
                "ffmpeg": {"ok": ffmpeg_ok, "path": ff_path, "encoders": hw_snap.available_encoders},
                "ffprobe": {"ok": fp_path is not None, "path": fp_path or "ffmpeg fallback"},
                "ollama": {"ok": ollama_ok, "base_url": cfg.llm_base_url, "model": cfg.llm_model},
                "piper": {"ok": bool(piper_exe and piper_model_exists), "backend": cfg.tts_backend},
                "whisper": {
                    "ok": whisper_ok,
                    "model": hw_plan.whisper_model,
                    "device": hw_plan.whisper_device,
                    "compute_type": hw_plan.whisper_compute_type,
                    "cuda_available": cuda_available,
                    "gpu_name": gpu_name,
                },
                "diffusers": {
                    "ok": diffusers_ok,
                    "model": cfg.sdxl_model_id,
                    "device": hw_plan.diffusers_device,
                    "steps": hw_plan.diffusers_steps,
                    "resolution": f"{hw_plan.diffusers_width}x{hw_plan.diffusers_height}",
                    "commercial_safe_mode": cfg.commercial_safe_mode,
                },
                "yt_dlp": {"ok": ytdlp_ok},
                "oauth": {
                    "client_secrets": cfg.youtube_client_secrets.exists(),
                    "profiles": oauth_profiles,
                },
            },
            "stats": {
                **store.get_dashboard_stats(),
                "max_daily_api_uploads": cfg.max_daily_api_uploads,
            },
        }

    @app.get("/api/hardware")
    def api_get_hardware():
        try:
            ff_path = resolve_ffmpeg_bin(cfg.ffmpeg_bin)
        except RuntimeError:
            ff_path = ""
        snap = detect_hardware(
            override=getattr(cfg, "hardware_profile", "auto"),  # type: ignore[arg-type]
            ffmpeg_bin=ff_path,
        )
        return {
            "hardware": snap.to_dict(),
            "optimization_plan": build_optimization_plan(snap).to_dict(),
        }

    @app.post("/api/hardware/profile")
    def api_set_hardware_profile(req: HardwareProfileRequest):
        saved = save_hardware_override(hw_profile_file, req.profile)
        cfg.hardware_profile = saved
        try:
            ff_path = resolve_ffmpeg_bin(cfg.ffmpeg_bin)
        except RuntimeError:
            ff_path = ""
        snap = detect_hardware(override=saved, ffmpeg_bin=ff_path)
        return {
            "hardware": snap.to_dict(),
            "optimization_plan": build_optimization_plan(snap).to_dict(),
        }

    @app.get("/api/jobs")
    def api_jobs(
        profile: str = Query(default=""),
        status: str = Query(default=""),
        limit: int = Query(default=100, ge=1, le=500),
    ):
        rows = store.list_jobs_filtered(profile=profile, status=status, limit=limit)
        out_dir_resolved = cfg.output_dir.resolve()
        quar_dir_resolved = cfg.quarantine_dir.resolve()

        enriched: List[Dict[str, Any]] = []
        for row in rows:
            raw_path = row.get("rendered_path")
            preview_url = None
            media_bucket = None
            media_filename = None
            if raw_path:
                p = Path(str(raw_path))
                if not p.is_absolute():
                    p = (root_dir / p).resolve()
                else:
                    p = p.resolve()
                if p.exists() and p.is_file():
                    if p.parent == out_dir_resolved and p.is_relative_to(out_dir_resolved):
                        media_bucket = "rendered"
                        media_filename = p.name
                        preview_url = f"/media/rendered/{p.name}"
                    elif p.parent == quar_dir_resolved and p.is_relative_to(quar_dir_resolved):
                        media_bucket = "quarantine"
                        media_filename = p.name
                        preview_url = f"/media/quarantine/{p.name}"
            vid = row.get("youtube_video_id")
            enriched.append(
                {
                    **row,
                    "made_for_kids": bool(row.get("made_for_kids")),
                    "contains_synthetic_media": bool(row.get("contains_synthetic_media")),
                    "preview_url": preview_url,
                    "media_bucket": media_bucket,
                    "media_filename": media_filename,
                    "youtube_url": f"https://youtube.com/shorts/{vid}" if vid else None,
                }
            )
        return {"jobs": enriched}

    @app.get("/api/analytics")
    def api_analytics(profile: str = Query(default="")):
        prof_settings = Settings.from_env(profile=profile if profile in VALID_PROFILES else "default")
        prof_settings.db_path = cfg.db_path
        sync = YouTubeAnalyticsSync(settings=prof_settings, store=store)
        guidance = sync.build_retention_guidance(profile=profile or "default")
        metrics = store.get_retention_rows(profile=profile)
        return {
            "profile": profile or "all",
            "guidance": guidance,
            "metrics": metrics,
        }

    @app.get("/api/config/streamers")
    def api_config_streamers():
        if not cfg.streamers_path.exists():
            return {"streamers": [], "default_clips_per_run": 3}
        data = json.loads(cfg.streamers_path.read_text(encoding="utf-8"))
        return data

    @app.get("/api/config/profiles")
    def api_config_profiles():
        if not cfg.profiles_path.exists():
            return {"profiles": {}}
        raw = json.loads(cfg.profiles_path.read_text(encoding="utf-8")).get("profiles", {})
        safe_profiles: Dict[str, Any] = {}
        for pname, pinfo in raw.items():
            tpath = Path(str(pinfo.get("token_path", "")))
            safe_profiles[pname] = {
                "made_for_kids": bool(pinfo.get("made_for_kids", False)),
                "category_id": str(pinfo.get("category_id", "")),
                "schedule_slots_local": list(pinfo.get("schedule_slots_local", [])),
                "description": str(pinfo.get("description", "")),
                "token_present": tpath.exists() if str(tpath) else False,
            }
        return {"profiles": safe_profiles}

    @app.post("/api/run")
    def api_run(req: RunRequest):
        if start_workers:
            job_queue.start()
        cmds = build_commands_for_action(
            action=req.action,
            profile=req.profile,
            streamer=req.streamer,
            genre=req.genre,
            count=req.count,
            dry_run=req.dry_run,
        )
        label = req.action
        if req.action == "clip_streamer" and req.streamer.strip():
            label = f"clip_streamer ({req.streamer.strip()})"
        elif req.action == "sync_analytics" and req.profile:
            label = f"sync_analytics ({req.profile})"
        rec = job_queue.enqueue(
            action=req.action,
            profile=req.profile or ("streamers" if req.action == "clip_streamer" else req.action),
            dry_run=req.dry_run,
            commands=cmds,
            summary=f"{label} {'[DRY-RUN]' if req.dry_run else '[LIVE]'}",
        )
        return rec.to_dict()

    @app.get("/api/tasks")
    def api_tasks():
        return {"tasks": job_queue.list_tasks()}

    @app.get("/api/tasks/{task_id}/logs")
    def api_task_logs(task_id: str):
        data = job_queue.get_task_logs(task_id)
        if data is None:
            raise HTTPException(status_code=404, detail="Task not found")
        return data

    @app.get("/api/autopilot")
    def api_get_autopilot():
        return autopilot.load_config().model_dump()

    @app.post("/api/autopilot")
    def api_save_autopilot(req: AutopilotConfig):
        saved = autopilot.save_config(req)
        return saved.model_dump()

    @app.get("/media/rendered/{filename:path}")
    def serve_rendered_media(filename: str):
        target = _resolve_safe_media_path(cfg.output_dir, filename)
        return FileResponse(target, media_type="video/mp4")

    @app.get("/media/quarantine/{filename:path}")
    def serve_quarantine_media(filename: str):
        target = _resolve_safe_media_path(cfg.quarantine_dir, filename)
        return FileResponse(target, media_type="video/mp4")

    @app.delete("/api/media/{bucket}/{filename:path}")
    def delete_media(bucket: str, filename: str):
        if bucket == "rendered":
            base = cfg.output_dir
        elif bucket == "quarantine":
            base = cfg.quarantine_dir
        else:
            raise HTTPException(status_code=404, detail="Unknown media bucket")
        target = _resolve_safe_media_path(base, filename)
        target.unlink()
        return {"deleted": True, "bucket": bucket, "filename": filename}

    return app


app = create_app(start_workers=False)
