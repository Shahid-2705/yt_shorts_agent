"""CLI entrypoint for the local YouTube Shorts Agentic AI."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from yt_agent.analytics_store import AnalyticsStore
from yt_agent.analytics_sync import YouTubeAnalyticsSync
from yt_agent.config import Settings, is_non_commercial_image_model
from yt_agent.llm_client import LocalLLMClient
from yt_agent.pipeline import YouTubeShortsAgent
from yt_agent.tts_engine import resolve_piper_bin
from yt_agent.video_editor import resolve_ffmpeg_bin, resolve_ffprobe_bin


def cmd_doctor(settings: Settings) -> int:
    print("=== Local YouTube Shorts Agent: Environment Check ===")
    print(
        f"[INFO] Active profile: {settings.active_profile} "
        f"(made_for_kids={settings.default_made_for_kids}, token={settings.youtube_token_path})"
    )
    try:
        ff_path = resolve_ffmpeg_bin(settings.ffmpeg_bin)
        ffmpeg_ok = True
    except RuntimeError:
        ff_path = "not found"
        ffmpeg_ok = False
    fp_path = resolve_ffprobe_bin(settings.ffprobe_bin)
    from yt_agent.hardware import build_optimization_plan, detect_hardware

    hw_snap = detect_hardware(
        override=getattr(settings, "hardware_profile", "auto"),  # type: ignore[arg-type]
        ffmpeg_bin=ff_path if ffmpeg_ok else "",
    )
    hw_plan = build_optimization_plan(hw_snap)
    print(
        f"[OK] Hardware Tier: {hw_snap.active_tier.upper()} "
        f"(detected={hw_snap.detected_tier}, override={hw_snap.override}, "
        f"gpu={hw_snap.gpu_name}, threads={hw_snap.optimal_threads}/{hw_snap.cpu_threads}, "
        f"ram={hw_snap.ram_used_gb}/{hw_snap.ram_total_gb} GB)"
    )
    print(f"[INFO] Optimization Plan: {hw_plan.notes}")
    print(f"[INFO] FFmpeg Encoders: {', '.join(hw_snap.available_encoders)}")
    print(f"[{'OK' if ffmpeg_ok else 'MISSING'}] FFmpeg ({ff_path})")
    print(
        f"[{'OK' if fp_path else 'FALLBACK'}] FFprobe "
        f"({fp_path or 'using ffmpeg -i metadata fallback'})"
    )

    try:
        import faster_whisper  # noqa: F401
        whisper_ok = True
    except ImportError:
        whisper_ok = False
    cuda_info = "cpu"
    try:
        import torch

        if torch.cuda.is_available():
            cuda_info = f"cuda ({torch.cuda.get_device_name(0)})"
    except ImportError:
        pass
    print(
        f"[{'OK' if whisper_ok else 'MISSING'}] faster-whisper "
        f"(model={settings.whisper_model}, device={settings.whisper_device}, "
        f"compute={settings.whisper_compute_type}, detected={cuda_info})"
    )

    llm_ok = LocalLLMClient(settings).health_check()
    print(f"[{'OK' if llm_ok else 'OFFLINE'}] Local LLM ({settings.llm_base_url}, model={settings.llm_model})")

    piper_exe = resolve_piper_bin(settings.piper_bin)
    piper_ready = (piper_exe is not None) and Path(settings.piper_model_path).exists()
    try:
        import pyttsx3  # noqa: F401
        pyttsx3_ok = True
    except ImportError:
        pyttsx3_ok = False
    try:
        import edge_tts  # noqa: F401
        edge_ok = True
    except ImportError:
        edge_ok = False

    tts_ok = (
        settings.tts_backend == "none"
        or (settings.tts_backend == "edge" and (edge_ok or piper_ready or pyttsx3_ok))
        or (settings.tts_backend == "piper" and (piper_ready or pyttsx3_ok))
        or (settings.tts_backend == "pyttsx3" and pyttsx3_ok)
    )
    tts_note = settings.tts_backend
    if settings.tts_backend == "edge":
        fallbacks = []
        if piper_ready:
            fallbacks.append("piper")
        if pyttsx3_ok:
            fallbacks.append("pyttsx3")
        fb_str = " -> ".join(fallbacks) if fallbacks else "none"
        if edge_ok:
            tts_note = (
                f"edge-tts ({settings.edge_tts_voice}, rate={settings.edge_tts_rate}) "
                f"[fallback: {fb_str}]"
            )
        elif piper_ready:
            tts_note = f"edge-tts missing -> piper ({piper_exe})"
        elif pyttsx3_ok:
            tts_note = "edge-tts missing -> pyttsx3 fallback"
    elif settings.tts_backend == "piper":
        if piper_ready:
            tts_note = f"piper ({piper_exe})"
        elif pyttsx3_ok:
            tts_note = "piper -> pyttsx3 fallback"
    print(f"[{'OK' if tts_ok else 'CHECK'}] Local TTS backend ({tts_note})")
    print(f"[INFO] Clip layout: {settings.clip_layout}")

    secrets_ok = settings.youtube_client_secrets.exists()
    print(f"[{'OK' if secrets_ok else 'MISSING'}] YouTube OAuth client_secrets.json ({settings.youtube_client_secrets})")

    try:
        import accelerate  # noqa: F401
        import diffusers  # noqa: F401

        diffusers_ok = True
    except ImportError:
        diffusers_ok = False
    mode_label = "commercial-safe" if settings.commercial_safe_mode else "non-commercial testing"
    print(
        f"[{'OK' if diffusers_ok else 'MISSING'}] diffusers + accelerate "
        f"(model={settings.sdxl_model_id}, steps={settings.sdxl_steps}, "
        f"cfg={settings.sdxl_guidance_scale}, {settings.sdxl_width}x{settings.sdxl_height}, "
        f"mode={mode_label})"
    )
    if settings.commercial_safe_mode and is_non_commercial_image_model(settings.sdxl_model_id):
        print(
            f"[WARN] '{settings.sdxl_model_id}' is licensed for non-commercial research only and is "
            "blocked while COMMERCIAL_SAFE_MODE=true. Switch to 'segmind/SSD-1B' (Apache-2.0) or "
            "set COMMERCIAL_SAFE_MODE=false for local non-commercial testing only."
        )
    elif not settings.commercial_safe_mode:
        print(
            f"[NOTICE] COMMERCIAL_SAFE_MODE=false ({settings.sdxl_model_id}): "
            "restricted to personal/non-commercial local testing only."
        )

    try:
        import yt_dlp  # noqa: F401

        ytdlp_ok = True
    except ImportError:
        ytdlp_ok = False
    print(f"[{'OK' if ytdlp_ok else 'MISSING'}] yt-dlp")

    for label, p in (
        ("Character Bible", settings.character_bible_path),
        ("Profiles Registry", settings.profiles_path),
        ("Streamers Watchlist", settings.streamers_path),
        ("Comedy Bible", settings.comedy_bible_path),
    ):
        print(f"[{'OK' if p.exists() else 'MISSING'}] {label} ({p})")
    return 0 if ffmpeg_ok else 1


def _print_job_summary(state) -> int:
    print(f"\nJob ID:        {state.job_id}")
    print(f"Profile:       {state.profile}")
    print(f"Status:        {state.status}")
    print(f"Made for Kids: {state.made_for_kids}")
    if state.kids_plan:
        print(f"Topic:         {state.kids_plan.topic}")
        print(f"Scenes:        {len(state.kids_plan.scenes)}")
    if getattr(state, "source_age_hours", None) is not None:
        print(f"Source Age:    {state.source_age_hours:.1f} hours")
    if state.rendered_video_path:
        print(f"Output:        {state.rendered_video_path} ({state.rendered_duration_sec:.2f}s)")
    if state.transform_plan and state.transform_plan.main_clip_duration_sec > 0:
        tp = state.transform_plan
        intro_seg = round(tp.intro_duration_sec + 0.2, 2) if tp.intro_duration_sec > 0 else 0.0
        outro_seg = round(tp.outro_duration_sec + 0.3, 2) if tp.outro_duration_sec > 0 else 0.0
        if tp.intro_hook_text:
            print(f"Top Headline:  {tp.intro_hook_text} ({len(tp.intro_hook_text)} chars)")
        print(
            f"Sandwich:      intro={intro_seg:.2f}s (tts={tp.intro_duration_sec:.2f}s) | "
            f"main_clip={tp.main_clip_duration_sec:.2f}s | "
            f"outro={outro_seg:.2f}s (tts={tp.outro_duration_sec:.2f}s)"
        )
    if state.seo:
        print(f"Title:         {state.seo.title} ({len(state.seo.title)} chars)")
        print(f"Publish At:    {state.seo.scheduled_publish_at_utc}")
    if state.compliance:
        print(
            f"Compliance:    passed={state.compliance.passed} "
            f"score={state.compliance.score}/100 "
            f"transformative_ratio={state.compliance.transformative_ratio}"
        )
        for r in state.compliance.reasons:
            print(f"  - BLOCKED: {r}")
        for w in state.compliance.warnings:
            print(f"  - WARN: {w}")
    if state.youtube_video_id:
        print(f"YouTube ID:    https://youtube.com/shorts/{state.youtube_video_id}")
    if state.error:
        print(f"Error:         {state.error}", file=sys.stderr)
        return 1
    return 0


def cmd_run(args: argparse.Namespace, settings: Settings) -> int:
    agent = YouTubeShortsAgent(settings)
    source = Path(args.file)
    if not source.exists():
        print(f"Error: file not found: {source}", file=sys.stderr)
        return 1

    state = agent.run_job(
        source_path=source,
        source_kind=args.kind,
        source_attribution=args.credit or "",
        dry_run=args.dry_run,
    )
    return _print_job_summary(state)


def cmd_batch(args: argparse.Namespace, settings: Settings) -> int:
    settings.ensure_dirs()
    agent = YouTubeShortsAgent(settings)
    exts = {".mp4", ".mov", ".mkv", ".webm"}
    pairs = [
        ("own", settings.own_input_dir),
        ("clip", settings.clip_input_dir),
    ]
    processed = 0
    for kind, folder in pairs:
        for path in sorted(folder.iterdir()):
            if path.is_file() and path.suffix.lower() in exts:
                print(f"Processing [{kind}] {path.name} ...")
                state = agent.run_job(
                    source_path=path,
                    source_kind=kind,  # type: ignore[arg-type]
                    source_attribution=f"Clipped commentary on {path.stem}",
                    dry_run=args.dry_run,
                )
                print(f"  -> {state.status} (score={state.compliance.score if state.compliance else 'N/A'})")
                processed += 1
    print(f"Batch complete. Processed {processed} video(s).")
    return 0


def cmd_generate(args: argparse.Namespace, settings: Settings) -> int:
    agent = YouTubeShortsAgent(settings)
    state = agent.run_kids_generation(genre=args.genre, dry_run=args.dry_run)
    return _print_job_summary(state)


def cmd_sync_analytics(args: argparse.Namespace, settings: Settings) -> int:
    store = AnalyticsStore(settings.db_path)
    sync = YouTubeAnalyticsSync(settings, store)
    synced = sync.sync_channel_metrics(days=args.days)
    guidance = sync.build_retention_guidance(settings.active_profile)
    print(f"Synced {synced} video metric row(s) for profile '{settings.active_profile}'.")
    print(f"Retention guidance: {guidance}")
    return 0


def cmd_clip_streamer(args: argparse.Namespace, settings: Settings) -> int:
    agent = YouTubeShortsAgent(settings)
    count = getattr(args, "count", None)
    if count is None:
        if args.streamer.strip():
            count = 1
        else:
            from yt_agent.streamer_fetcher import load_streamers_config

            try:
                cfg = load_streamers_config(settings.streamers_path)
                count = int(cfg.get("default_clips_per_run", 3))
            except Exception:
                count = 3

    if count <= 1:
        state = agent.run_streamer_clip(streamer_name=args.streamer, dry_run=args.dry_run)
        return _print_job_summary(state)

    states = agent.run_streamer_batch(
        streamer_name=args.streamer,
        count=count,
        dry_run=args.dry_run,
    )
    rc = 0
    for st in states:
        rc |= _print_job_summary(st)
    return rc


def cmd_generate_comedy(args: argparse.Namespace, settings: Settings) -> int:
    agent = YouTubeShortsAgent(settings)
    state = agent.run_comedy_generation(dry_run=args.dry_run)
    return _print_job_summary(state)


def cmd_history(settings: Settings) -> int:
    store = AnalyticsStore(settings.db_path)
    jobs = store.list_jobs()
    if not jobs:
        print("No jobs recorded yet.")
        return 0
    for j in jobs:
        print(
            f"{j['job_id']} | {str(j.get('profile') or 'default'):9s} | "
            f"{j['source_kind']:9s} | kids={int(bool(j.get('made_for_kids')))} | "
            f"{j['status']:17s} | score={str(j['compliance_score']):>3s} | "
            f"{j['scheduled_publish_at_utc']} | {j['title']}"
        )
    return 0


def cmd_dashboard(args: argparse.Namespace, settings: Settings) -> int:
    import uvicorn

    from yt_agent.web_app import create_app

    host = str(args.host).strip()
    if host not in ("127.0.0.1", "localhost", "::1"):
        print("Refusing non-loopback host; forcing 127.0.0.1 for local safety.", file=sys.stderr)
        host = "127.0.0.1"
    app = create_app(settings=settings, start_workers=True)
    print(f"Starting YT Shorts Local Studio at http://{host}:{args.port}")
    uvicorn.run(app, host=host, port=int(args.port), log_level="info")
    return 0


def main() -> int:
    profile_choices = ["default", "kids", "streamers", "comedy"]
    parser = argparse.ArgumentParser(description="Local Agentic AI for YouTube Shorts")
    parser.add_argument("--env", default=None, help="Path to .env file")
    parser.add_argument(
        "--profile",
        choices=profile_choices,
        default="default",
        help="Channel profile from profiles.json (isolates OAuth token, schedule, and Made-for-Kids)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_doc = sub.add_parser("doctor", help="Check FFmpeg, local LLM, TTS, yt-dlp, diffusers & OAuth secrets")
    p_doc.add_argument("--profile", choices=profile_choices, default=None, dest="sub_profile")

    p_run = sub.add_parser("run", help="Process and auto-schedule a single video")
    p_run.add_argument("--file", required=True, help="Path to source video file")
    p_run.add_argument("--kind", choices=["own", "clip"], required=True, help="Video source type")
    p_run.add_argument("--credit", default="", help="Source attribution for clippings")
    p_run.add_argument("--dry-run", action="store_true", help="Render & audit without uploading")
    p_run.add_argument("--profile", choices=profile_choices, default=None, dest="sub_profile")

    p_batch = sub.add_parser("batch", help="Process all videos in inbox/own and inbox/clips")
    p_batch.add_argument("--dry-run", action="store_true", help="Render & audit without uploading")
    p_batch.add_argument("--profile", choices=profile_choices, default=None, dest="sub_profile")

    p_gen = sub.add_parser("generate", help="Autonomously generate & schedule a Kids AI Short")
    p_gen.add_argument(
        "--genre",
        choices=["auto", "story", "fun_fact"],
        default="auto",
        help="Episode genre (default: auto-alternating)",
    )
    p_gen.add_argument("--dry-run", action="store_true", help="Generate, render & audit without uploading")
    p_gen.add_argument("--profile", choices=profile_choices, default=None, dest="sub_profile")

    p_sync = sub.add_parser("sync-analytics", help="Sync YouTube Analytics API v2 retention metrics")
    p_sync.add_argument("--days", type=int, default=28, help="Lookback window in days (default: 28)")
    p_sync.add_argument("--profile", choices=profile_choices, default=None, dest="sub_profile")

    p_clip = sub.add_parser("clip-streamer", help="Fetch, transform & schedule streamer highlight Shorts")
    p_clip.add_argument("--streamer", default="", help="Filter watchlist creator name (e.g., IShowSpeed, N3on)")
    p_clip.add_argument("--count", type=int, default=None, help="Number of Shorts to clip across rotating streamers (default: 3, or 1 when --streamer is set)")
    p_clip.add_argument("--dry-run", action="store_true", help="Render & audit without uploading")
    p_clip.add_argument("--profile", choices=profile_choices, default=None, dest="sub_profile")

    p_com = sub.add_parser("generate-comedy", help="Generate Judge Jumbo's Jungle Pitch 3D comedy Short")
    p_com.add_argument("--dry-run", action="store_true", help="Generate, render & audit without uploading")
    p_com.add_argument("--profile", choices=profile_choices, default=None, dest="sub_profile")

    p_hist = sub.add_parser("history", help="List recent jobs and scheduled slots")
    p_hist.add_argument("--profile", choices=profile_choices, default=None, dest="sub_profile")

    p_dash = sub.add_parser("dashboard", help="Launch Local Studio Web Dashboard & Autopilot Scheduler")
    p_dash.add_argument("--host", default="127.0.0.1", help="Loopback bind address (default: 127.0.0.1)")
    p_dash.add_argument("--port", type=int, default=8765, help="HTTP port (default: 8765)")
    p_dash.add_argument("--profile", choices=profile_choices, default=None, dest="sub_profile")

    args = parser.parse_args()
    effective_profile = getattr(args, "sub_profile", None) or args.profile
    if effective_profile == "default":
        if args.command == "clip-streamer":
            effective_profile = "streamers"
        elif args.command == "generate-comedy":
            effective_profile = "comedy"

    settings = Settings.from_env(args.env, profile=effective_profile)

    if args.command == "doctor":
        return cmd_doctor(settings)
    if args.command == "run":
        return cmd_run(args, settings)
    if args.command == "batch":
        return cmd_batch(args, settings)
    if args.command == "generate":
        return cmd_generate(args, settings)
    if args.command == "sync-analytics":
        return cmd_sync_analytics(args, settings)
    if args.command == "clip-streamer":
        return cmd_clip_streamer(args, settings)
    if args.command == "generate-comedy":
        return cmd_generate_comedy(args, settings)
    if args.command == "history":
        return cmd_history(settings)
    if args.command == "dashboard":
        return cmd_dashboard(args, settings)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
