"""Stateful local agentic orchestrator for YouTube Shorts (own + transformative clips)."""

from __future__ import annotations

import shutil
import uuid
from pathlib import Path
from typing import List, Optional, Set

from .analytics_store import AnalyticsStore
from .analytics_sync import YouTubeAnalyticsSync
from .comedy_planner import ComedyEpisodePlanner, load_comedy_bible
from .compliance_gate import MonetizationComplianceGate
from .config import Settings
from .llm_client import LocalLLMClient, LocalLLMError
from .scene_generator import SceneImageGenerator
from .seo_packager import SEOPackager
from .state import (
    AgentState,
    ClipCandidate,
    SourceKind,
    TranscriptSegment,
    TransformPlan,
)
from .story_planner import KidsStoryPlanner
from .storybook_renderer import StorybookRenderer
from .streamer_fetcher import (
    StreamerClipFetcher,
    StreamerVideoCandidate,
    build_clipper_commentary_prompt,
    format_top_headline,
    pace_sandwich_line,
    sanitize_clipper_line,
    synthesize_sandwich_audio,
)
from .transcriber import LocalTranscriber
from .trend_analyzer import KidsTrendAnalyzer
from .tts_engine import LocalTTSEngine
from .video_editor import ShortsVideoEditor, probe_duration
from .youtube_uploader import YouTubeUploader


class YouTubeShortsAgent:
    """Runs the full local agent pipeline:
    Ingest -> Transcribe -> Select Segment -> Transformative Script & TTS ->
    FFmpeg 9:16 Render -> Monetization Compliance Gate -> SEO -> Auto-Schedule Upload.
    """

    def __init__(
        self,
        settings: Settings,
        llm: Optional[LocalLLMClient] = None,
        transcriber: Optional[LocalTranscriber] = None,
        tts: Optional[LocalTTSEngine] = None,
        editor: Optional[ShortsVideoEditor] = None,
        uploader: Optional[YouTubeUploader] = None,
        store: Optional[AnalyticsStore] = None,
        trend_analyzer: Optional[KidsTrendAnalyzer] = None,
        story_planner: Optional[KidsStoryPlanner] = None,
        scene_generator: Optional[SceneImageGenerator] = None,
        storybook_renderer: Optional[StorybookRenderer] = None,
        comedy_planner: Optional[ComedyEpisodePlanner] = None,
        streamer_fetcher: Optional[StreamerClipFetcher] = None,
        analytics_sync: Optional[YouTubeAnalyticsSync] = None,
    ) -> None:
        self.settings = settings
        self.settings.ensure_dirs()
        self.llm = llm or LocalLLMClient(settings)
        self.transcriber = transcriber or LocalTranscriber(settings)
        self.tts = tts or LocalTTSEngine(settings)
        self.editor = editor or ShortsVideoEditor(
            video_codec=settings.video_codec,
            ffmpeg_bin=settings.ffmpeg_bin,
            ffprobe_bin=settings.ffprobe_bin,
            clip_layout=settings.clip_layout,
            hardware_profile=getattr(settings, "hardware_profile", "auto"),
        )
        self.uploader = uploader or YouTubeUploader(settings)
        self.store = store or AnalyticsStore(settings.db_path)
        self.analytics_sync = analytics_sync or YouTubeAnalyticsSync(
            settings=settings, store=self.store, uploader=self.uploader
        )
        self.compliance_gate = MonetizationComplianceGate(settings, self.llm)
        self.seo_packager = SEOPackager(settings, self.llm)
        self.trend_analyzer = trend_analyzer or KidsTrendAnalyzer(settings, self.store)
        self.story_planner = story_planner or KidsStoryPlanner(settings, self.llm)
        self.comedy_planner = comedy_planner or ComedyEpisodePlanner(settings, self.llm)
        self.streamer_fetcher = streamer_fetcher or StreamerClipFetcher(settings, self.store)
        self.scene_generator = scene_generator or SceneImageGenerator(settings)
        self.storybook_renderer = storybook_renderer or StorybookRenderer(
            settings=settings,
            tts=self.tts,
            transcriber=self.transcriber,
        )

    def run_job(
        self,
        source_path: Path,
        source_kind: SourceKind,
        source_attribution: str = "",
        dry_run: bool = False,
    ) -> AgentState:
        job_id = f"{source_kind}_{uuid.uuid4().hex[:8]}"
        state = AgentState(
            job_id=job_id,
            source_path=source_path,
            source_kind=source_kind,
            source_attribution=source_attribution,
            profile=self.settings.active_profile,
            made_for_kids=self.settings.default_made_for_kids,
        )
        state.log("ingest", f"Started job for {source_path.name}", source_kind=source_kind)

        try:
            # Stage 1: Transcribe
            state.transcript = self.transcriber.transcribe(source_path)
            state.log("transcribe", f"Extracted {len(state.transcript)} segments")

            # Stage 2: Select best <= 58s high-retention segment
            total_dur = probe_duration(
                source_path,
                ffprobe_bin=self.settings.ffprobe_bin,
                ffmpeg_bin=self.settings.ffmpeg_bin,
            )
            analytics_hint = self.analytics_sync.build_retention_guidance(self.settings.active_profile)
            state.selected_clip = self._select_segment(state, total_dur, analytics_hint)
            state.log(
                "segment_select",
                f"Selected {state.selected_clip.start_sec:.1f}s-{state.selected_clip.end_sec:.1f}s",
                hook=state.selected_clip.hook_title,
            )

            # Stage 3: Build transformative plan (+ local commentary TTS for clips)
            state.transform_plan = self._build_transform_plan(state, job_id)
            state.log(
                "transform_plan",
                "Prepared transformative packaging",
                commentary_sec=state.transform_plan.commentary_duration_sec,
            )

            # Stage 4: Render 9:16 vertical Short via FFmpeg
            rendered_path = self.settings.output_dir / f"{job_id}_short.mp4"
            if source_kind == "clip":
                sandwich = self.editor.render_clipper_sandwich(
                    source_video=source_path,
                    output_video=rendered_path,
                    start_sec=state.selected_clip.start_sec,
                    end_sec=state.selected_clip.end_sec,
                    segments=state.transcript,
                    top_headline=state.transform_plan.intro_hook_text,
                    intro_wav=state.transform_plan.intro_audio_path,
                    outro_wav=state.transform_plan.outro_audio_path,
                    max_duration_sec=self.settings.max_short_duration_sec,
                )
                state.rendered_duration_sec = sandwich.total_duration_sec
                state.transform_plan.main_clip_duration_sec = sandwich.main_duration_sec
                state.rendered_video_path = rendered_path
                state.log(
                    "render",
                    (
                        f"Rendered 9:16 Sandwich Short ({sandwich.total_duration_sec:.2f}s = "
                        f"intro {sandwich.intro_duration_sec:.2f}s + main {sandwich.main_duration_sec:.2f}s "
                        f"+ outro {sandwich.outro_duration_sec:.2f}s)"
                    ),
                    path=str(rendered_path),
                    intro_sec=sandwich.intro_duration_sec,
                    main_sec=sandwich.main_duration_sec,
                    outro_sec=sandwich.outro_duration_sec,
                )
            else:
                state.rendered_duration_sec = self.editor.render_short(
                    source_video=source_path,
                    output_video=rendered_path,
                    start_sec=state.selected_clip.start_sec,
                    end_sec=state.selected_clip.end_sec,
                    segments=state.transcript,
                    hook_banner=state.transform_plan.intro_hook_text,
                    commentary_wav=state.transform_plan.commentary_audio_path,
                    max_duration_sec=self.settings.max_short_duration_sec,
                )
                state.rendered_video_path = rendered_path
                state.log(
                    "render",
                    f"Rendered 9:16 Short ({state.rendered_duration_sec:.1f}s)",
                    path=str(rendered_path),
                )

            # Stage 5: SEO Packaging + Next Publish Slot
            taken_slots = self.store.get_scheduled_slots_utc()
            state.seo = self.seo_packager.build_package(state, analytics_hint, taken_slots)
            state.log(
                "seo",
                f"Packaged title '{state.seo.title}'",
                publish_at=state.seo.scheduled_publish_at_utc,
            )

            # Stage 6: Monetization Compliance Gate
            recent_titles = self.store.get_recent_titles()
            state.compliance = self.compliance_gate.evaluate(
                state=state,
                recent_titles=recent_titles,
                candidate_title=state.seo.title,
            )
            state.log(
                "compliance",
                f"Passed={state.compliance.passed} score={state.compliance.score}",
                reasons=state.compliance.reasons,
            )

            if not state.compliance.passed:
                quarantine_dest = self.settings.quarantine_dir / rendered_path.name
                shutil.move(str(rendered_path), str(quarantine_dest))
                state.rendered_video_path = quarantine_dest
                state.status = "quarantined"
                self.store.save_job(state)
                return state

            # Stage 7: Auto-Schedule Public Upload (with daily quota guard)
            if dry_run:
                state.status = "dry_run_scheduled"
                state.log("upload", "Dry-run complete; skipped YouTube API call")
            else:
                uploads_today = self.store.count_uploads_today_utc()
                if uploads_today >= self.settings.max_daily_api_uploads:
                    state.status = "deferred_quota"
                    state.log(
                        "upload",
                        f"Daily cap reached ({uploads_today}/{self.settings.max_daily_api_uploads})",
                    )
                else:
                    state.youtube_video_id = self.uploader.upload_scheduled_short(
                        video_path=rendered_path,
                        seo=state.seo,
                        contains_synthetic_media=state.compliance.contains_synthetic_media,
                        schedule_public=True,
                    )
                    state.status = "scheduled"
                    state.log(
                        "upload",
                        f"Scheduled video {state.youtube_video_id} for {state.seo.scheduled_publish_at_utc}",
                    )

        except Exception as exc:
            state.status = "failed"
            state.error = str(exc)
            state.log("error", str(exc))

        self.store.save_job(state)
        return state

    def run_kids_generation(
        self,
        genre: str = "auto",
        dry_run: bool = False,
    ) -> AgentState:
        """Runs the autonomous Kids AI Shorts pipeline with strict sequential VRAM handoff."""
        if self.settings.active_profile in ("streamers", "comedy"):
            raise ValueError(
                f"Profile isolation blocked: cannot run Made-for-Kids generation on '{self.settings.active_profile}' profile."
            )
        job_id = f"kids_{uuid.uuid4().hex[:8]}"
        state = AgentState(
            job_id=job_id,
            source_path=self.settings.character_bible_path,
            source_kind="kids_ai",
            source_attribution="Original Milo & Pip AI Storybook",
            profile=self.settings.active_profile,
            made_for_kids=True,
        )
        state.log("ingest", f"Started autonomous kids_ai job (genre={genre})")

        try:
            # Stage 1: Trend Analysis & Storyboard (Ollama LLM -> immediate VRAM eviction)
            try:
                trend = self.trend_analyzer.select_topic(genre=genre, dry_run=dry_run)
                state.episode_genre = trend.genre
                state.log("trend", f"Selected topic '{trend.topic}'", genre=trend.genre, source=trend.source)

                analytics_hint = self.analytics_sync.build_retention_guidance(self.settings.active_profile)
                state.kids_plan = self.story_planner.build_plan(trend, analytics_hint)
                state.log(
                    "storyboard",
                    f"Planned {len(state.kids_plan.scenes)} scenes",
                    title_idea=state.kids_plan.title_idea,
                )
            finally:
                self.llm.unload_model()

            # Stage 2: Scene Image Generation (SDXL-Turbo fp16 -> strict finally VRAM cleanup)
            scene_dir = self.settings.output_dir / f"{job_id}_scenes"
            gen_stats = self.scene_generator.generate_scenes(
                plan=state.kids_plan,
                output_dir=scene_dir,
                job_id=job_id,
            )
            state.log("scene_generate", f"Generated {gen_stats['count']} scene images", **gen_stats)

            # Stage 3: Per-Scene Voiceover (CPU Piper TTS)
            est_dur = self.storybook_renderer.synthesize_scene_audio(
                plan=state.kids_plan,
                output_dir=scene_dir,
                job_id=job_id,
                max_total_sec=min(57.0, self.settings.max_short_duration_sec),
            )
            state.log("tts", f"Synthesized per-scene audio (est {est_dur:.2f}s)")

            # Stage 4 & 5: FFmpeg Ken Burns render + faster-whisper alignment + kids ASS captions
            rendered_path = self.settings.output_dir / f"{job_id}_short.mp4"
            final_dur, segments = self.storybook_renderer.render_episode(
                plan=state.kids_plan,
                output_video=rendered_path,
                job_id=job_id,
            )
            state.transcript = segments
            state.rendered_video_path = rendered_path
            state.rendered_duration_sec = final_dur
            state.log("render", f"Rendered 9:16 Kids Short ({final_dur:.2f}s)", path=str(rendered_path))

            # Stage 6: SEO & Kids Compliance Gate (Ollama LLM -> immediate VRAM eviction)
            try:
                taken_slots = self.store.get_scheduled_slots_utc()
                state.seo = self.seo_packager.build_kids_package(
                    state=state,
                    analytics_hint=analytics_hint,
                    already_scheduled_utc=taken_slots,
                )
                state.log(
                    "seo",
                    f"Packaged kids title '{state.seo.title}'",
                    publish_at=state.seo.scheduled_publish_at_utc,
                )

                recent_titles = self.store.get_recent_titles()
                state.compliance = self.compliance_gate.evaluate_kids_episode(
                    state=state,
                    recent_titles=recent_titles,
                    candidate_title=state.seo.title,
                )
                state.log(
                    "compliance",
                    f"Passed={state.compliance.passed} score={state.compliance.score}",
                    made_for_kids=state.made_for_kids,
                    reasons=state.compliance.reasons,
                )
            finally:
                self.llm.unload_model()

            if not state.compliance.passed:
                quarantine_dest = self.settings.quarantine_dir / rendered_path.name
                shutil.move(str(rendered_path), str(quarantine_dest))
                state.rendered_video_path = quarantine_dest
                state.status = "quarantined"
                self.store.save_job(state)
                return state

            # Stage 7: Auto-Schedule Public Upload (COPPA selfDeclaredMadeForKids=True)
            if dry_run:
                state.status = "dry_run_scheduled"
                state.log("upload", "Dry-run complete; skipped YouTube API call")
            else:
                uploads_today = self.store.count_uploads_today_utc()
                if uploads_today >= self.settings.max_daily_api_uploads:
                    state.status = "deferred_quota"
                    state.log(
                        "upload",
                        f"Daily cap reached ({uploads_today}/{self.settings.max_daily_api_uploads})",
                    )
                else:
                    state.youtube_video_id = self.uploader.upload_scheduled_short(
                        video_path=rendered_path,
                        seo=state.seo,
                        contains_synthetic_media=state.compliance.contains_synthetic_media,
                        schedule_public=True,
                        made_for_kids=True,
                    )
                    state.status = "scheduled"
                    state.log(
                        "upload",
                        f"Scheduled Kids Short {state.youtube_video_id} for {state.seo.scheduled_publish_at_utc}",
                    )
        except Exception as exc:
            state.status = "failed"
            state.error = str(exc)
            state.log("error", str(exc))

        self.store.save_job(state)
        return state

    def _acquire_streamer_clip(
        self,
        candidates: List[StreamerVideoCandidate],
        state: AgentState,
        exclude_creators: Optional[Set[str]] = None,
    ) -> tuple[StreamerVideoCandidate, Path]:
        """Tries candidates in fair order, skipping age-gated/unavailable/live streams."""
        ordered = list(candidates)
        if exclude_creators:
            preferred = [c for c in ordered if c.creator not in exclude_creators]
            fallback = [c for c in ordered if c.creator in exclude_creators]
            ordered = preferred + fallback

        last_err: Optional[Exception] = None
        for cand in ordered[:12]:
            if self.store.is_source_processed(cand.url):
                continue
            try:
                meta = None
                if hasattr(self.streamer_fetcher, "inspect_candidate_metadata"):
                    meta = self.streamer_fetcher.inspect_candidate_metadata(cand)
                try:
                    local_mp4 = self.streamer_fetcher.download_bounded_clip(cand, metadata=meta)
                except TypeError:
                    local_mp4 = self.streamer_fetcher.download_bounded_clip(cand)
                state.source_attribution = cand.attribution
                state.creator_name = cand.creator
                state.source_age_hours = getattr(cand, "upload_age_hours", None)
                age_str = (
                    f"{state.source_age_hours:.1f}h old"
                    if state.source_age_hours is not None
                    else "age unknown"
                )
                print(f"[discover] Selected {cand.creator}: {cand.title} ({age_str})")
                state.log(
                    "discover",
                    f"Selected {cand.creator}: {cand.title} ({age_str})",
                    url=cand.url,
                    upload_age_hours=state.source_age_hours,
                )
                return cand, local_mp4
            except Exception as exc:
                last_err = exc
                msg = str(exc)
                state.log("skip_candidate", f"Skipped {cand.creator} ({cand.url}): {msg[:180]}")
                if any(
                    marker in msg
                    for marker in ("Sign in to confirm your age", "Skipping old VOD", "Video unavailable")
                ):
                    self.store.mark_source_processed(cand.url, cand.creator)
                continue

        raise RuntimeError(
            f"All {min(len(ordered), 12)} candidate stream VOD(s) failed to download: {last_err}"
        )

    def run_streamer_clip(
        self,
        streamer_name: str = "",
        dry_run: bool = False,
        candidates: Optional[List[StreamerVideoCandidate]] = None,
        exclude_creators: Optional[Set[str]] = None,
    ) -> AgentState:
        """Fetches an unclipped big-streamer stream VOD, adds transformative commentary, and schedules."""
        if self.settings.active_profile == "kids":
            raise ValueError(
                "Profile isolation blocked: cannot publish streamer clips on the 'kids' profile."
            )
        job_id = f"streamer_{uuid.uuid4().hex[:8]}"
        state = AgentState(
            job_id=job_id,
            source_path=self.settings.streamers_path,
            source_kind="clip",
            profile=self.settings.active_profile,
            episode_genre="streamer_clip",
            made_for_kids=False,
        )
        state.log("ingest", f"Discovering streamer clips (filter='{streamer_name or 'all'}')")

        try:
            cand_pool = (
                list(candidates)
                if candidates is not None
                else self.streamer_fetcher.discover_candidates(streamer_name=streamer_name)
            )
            if not cand_pool:
                raise RuntimeError(
                    "No new unprocessed streamer videos found matching streamers.json filters."
                )
            chosen, local_mp4 = self._acquire_streamer_clip(
                candidates=cand_pool,
                state=state,
                exclude_creators=exclude_creators,
            )
            state.source_path = local_mp4
            total_dur = probe_duration(
                local_mp4,
                ffprobe_bin=self.settings.ffprobe_bin,
                ffmpeg_bin=self.settings.ffmpeg_bin,
            )

            # Scoped Whisper transcription (auto VRAM cleanup)
            state.transcript = self.transcriber.transcribe(local_mp4)
            state.log("transcribe", f"Extracted {len(state.transcript)} segments")

            # Ollama hype selection + paced commentary + Piper TTS -> evict Ollama
            retention_guidance = self.analytics_sync.build_retention_guidance(
                self.settings.active_profile
            )
            try:
                clip_cand, transform_plan = self.streamer_fetcher.plan_streamer_clip(
                    media_path=local_mp4,
                    creator_name=chosen.creator,
                    attribution=chosen.attribution,
                    transcript=state.transcript,
                    total_duration=total_dur,
                    llm=self.llm,
                    tts=self.tts,
                    job_id=job_id,
                    retention_guidance=retention_guidance,
                )
            finally:
                self.llm.unload_model()

            state.selected_clip = clip_cand
            state.transform_plan = transform_plan
            state.log(
                "transform_plan",
                f"Selected {clip_cand.start_sec:.1f}s-{clip_cand.end_sec:.1f}s with commentary",
                commentary_sec=transform_plan.commentary_duration_sec,
            )

            rendered_path = self.settings.output_dir / f"{job_id}_short.mp4"
            sandwich = self.editor.render_clipper_sandwich(
                source_video=local_mp4,
                output_video=rendered_path,
                start_sec=clip_cand.start_sec,
                end_sec=clip_cand.end_sec,
                segments=state.transcript,
                top_headline=transform_plan.intro_hook_text,
                intro_wav=transform_plan.intro_audio_path,
                outro_wav=transform_plan.outro_audio_path,
                max_duration_sec=min(32.0, self.settings.max_short_duration_sec),
            )
            state.rendered_duration_sec = sandwich.total_duration_sec
            transform_plan.main_clip_duration_sec = sandwich.main_duration_sec
            state.rendered_video_path = rendered_path
            state.log(
                "render",
                (
                    f"Rendered 9:16 Streamer Sandwich ({sandwich.total_duration_sec:.2f}s = "
                    f"intro {sandwich.intro_duration_sec:.2f}s + main {sandwich.main_duration_sec:.2f}s "
                    f"+ outro {sandwich.outro_duration_sec:.2f}s)"
                ),
                path=str(rendered_path),
                intro_sec=sandwich.intro_duration_sec,
                main_sec=sandwich.main_duration_sec,
                outro_sec=sandwich.outro_duration_sec,
            )

            try:
                taken_slots = self.store.get_scheduled_slots_utc()
                state.seo = self.seo_packager.build_package(
                    state=state,
                    analytics_hint=retention_guidance,
                    already_scheduled_utc=taken_slots,
                )
                recent_titles = self.store.get_recent_titles()
                state.compliance = self.compliance_gate.evaluate(
                    state=state,
                    recent_titles=recent_titles,
                    candidate_title=state.seo.title,
                )
            finally:
                self.llm.unload_model()

            self.store.mark_source_processed(chosen.url, chosen.creator)
            if not state.compliance.passed:
                quarantine_dest = self.settings.quarantine_dir / rendered_path.name
                shutil.move(str(rendered_path), str(quarantine_dest))
                state.rendered_video_path = quarantine_dest
                state.status = "quarantined"
                self.store.save_job(state)
                return state

            if dry_run:
                state.status = "dry_run_scheduled"
                state.log("upload", "Dry-run complete; skipped YouTube API call")
            else:
                uploads_today = self.store.count_uploads_today_utc()
                if uploads_today >= self.settings.max_daily_api_uploads:
                    state.status = "deferred_quota"
                else:
                    state.youtube_video_id = self.uploader.upload_scheduled_short(
                        video_path=rendered_path,
                        seo=state.seo,
                        contains_synthetic_media=state.compliance.contains_synthetic_media,
                        schedule_public=True,
                        made_for_kids=False,
                    )
                    state.status = "scheduled"
        except Exception as exc:
            state.status = "failed"
            state.error = str(exc)
            state.log("error", str(exc))

        self.store.save_job(state)
        return state

    def run_streamer_batch(
        self,
        streamer_name: str = "",
        count: int = 3,
        dry_run: bool = False,
    ) -> List[AgentState]:
        """Clips up to `count` Shorts while rotating across distinct streamers."""
        if self.settings.active_profile == "kids":
            raise ValueError(
                "Profile isolation blocked: cannot publish streamer clips on the 'kids' profile."
            )
        target_count = max(1, int(count))
        candidates = self.streamer_fetcher.discover_candidates(streamer_name=streamer_name)
        if not candidates:
            return [self.run_streamer_clip(streamer_name=streamer_name, dry_run=dry_run, candidates=[])]

        results: List[AgentState] = []
        used_creators: Set[str] = set()
        for _ in range(target_count):
            remaining = [c for c in candidates if not self.store.is_source_processed(c.url)]
            if not remaining:
                break
            st = self.run_streamer_clip(
                streamer_name=streamer_name,
                dry_run=dry_run,
                candidates=remaining,
                exclude_creators=used_creators,
            )
            results.append(st)
            # Extract creator from discover log entry when available
            for entry in st.audit_log:
                if entry.get("stage") == "discover":
                    detail = str(entry.get("detail", ""))
                    if detail.startswith("Selected ") and ":" in detail:
                        used_creators.add(detail[len("Selected "):].split(":", 1)[0].strip())
                    break
            if st.status in ("deferred_quota", "failed"):
                break
        return results

    def run_comedy_generation(self, dry_run: bool = False) -> AgentState:
        """Generates an original 3D animal comedy skit ('Judge Jumbo's Jungle Pitch')."""
        if self.settings.active_profile == "kids":
            raise ValueError(
                "Profile isolation blocked: cannot publish general-audience comedy Shorts on the 'kids' profile."
            )
        job_id = f"comedy_{uuid.uuid4().hex[:8]}"
        state = AgentState(
            job_id=job_id,
            source_path=self.settings.comedy_bible_path,
            source_kind="comedy_ai",
            source_attribution="Original IP: Judge Jumbo's Jungle Pitch",
            profile=self.settings.active_profile,
            episode_genre="comedy",
            made_for_kids=False,
        )
        state.log("ingest", "Started Judge Jumbo's Jungle Pitch episode generation")

        try:
            bible = load_comedy_bible(self.settings.comedy_bible_path)
            comedy_neg = str(bible.get("negative_prompt", ""))
            retention_guidance = self.analytics_sync.build_retention_guidance(
                self.settings.active_profile
            )
            recent_titles = self.store.get_recent_titles()

            # Stage 1: Storyboard via Ollama -> evict VRAM before SDXL-Turbo
            try:
                state.kids_plan = self.comedy_planner.build_plan(
                    recent_titles=recent_titles,
                    retention_guidance=retention_guidance,
                )
                state.log(
                    "storyboard",
                    f"Planned {len(state.kids_plan.scenes)} comedy scenes",
                    title_idea=state.kids_plan.title_idea,
                )
            finally:
                self.llm.unload_model()

            # Stage 2: SDXL-Turbo Scene Generation (enable_model_cpu_offload + finally cleanup)
            scene_dir = self.settings.output_dir / f"{job_id}_scenes"
            gen_stats = self.scene_generator.generate_scenes(
                plan=state.kids_plan,
                output_dir=scene_dir,
                job_id=job_id,
                negative_prompt_override=comedy_neg,
            )
            state.log("scene_generate", f"Generated {gen_stats['count']} comedy scenes", **gen_stats)

            # Stage 3: Per-scene Piper TTS (30-45s snappy pacing)
            est_dur = self.storybook_renderer.synthesize_scene_audio(
                plan=state.kids_plan,
                output_dir=scene_dir,
                job_id=job_id,
                max_total_sec=min(48.0, self.settings.max_short_duration_sec),
            )
            state.log("tts", f"Synthesized comedy dialogue (est {est_dur:.2f}s)")

            # Stage 4 & 5: Ken Burns render + faster-whisper alignment + ASS captions
            rendered_path = self.settings.output_dir / f"{job_id}_short.mp4"
            final_dur, segments = self.storybook_renderer.render_episode(
                plan=state.kids_plan,
                output_video=rendered_path,
                job_id=job_id,
            )
            state.transcript = segments
            state.rendered_video_path = rendered_path
            state.rendered_duration_sec = final_dur
            state.log("render", f"Rendered 9:16 Comedy Short ({final_dur:.2f}s)", path=str(rendered_path))

            # Stage 6: Comedy SEO & Compliance Gate -> evict Ollama
            try:
                taken_slots = self.store.get_scheduled_slots_utc()
                state.seo = self.seo_packager.build_comedy_package(
                    state=state,
                    analytics_hint=retention_guidance,
                    already_scheduled_utc=taken_slots,
                )
                state.compliance = self.compliance_gate.evaluate_comedy_episode(
                    state=state,
                    recent_titles=recent_titles,
                    candidate_title=state.seo.title,
                )
                state.log(
                    "compliance",
                    f"Passed={state.compliance.passed} score={state.compliance.score}",
                    made_for_kids=state.made_for_kids,
                    reasons=state.compliance.reasons,
                )
            finally:
                self.llm.unload_model()

            if not state.compliance.passed:
                quarantine_dest = self.settings.quarantine_dir / rendered_path.name
                shutil.move(str(rendered_path), str(quarantine_dest))
                state.rendered_video_path = quarantine_dest
                state.status = "quarantined"
                self.store.save_job(state)
                return state

            if dry_run:
                state.status = "dry_run_scheduled"
                state.log("upload", "Dry-run complete; skipped YouTube API call")
            else:
                uploads_today = self.store.count_uploads_today_utc()
                if uploads_today >= self.settings.max_daily_api_uploads:
                    state.status = "deferred_quota"
                else:
                    state.youtube_video_id = self.uploader.upload_scheduled_short(
                        video_path=rendered_path,
                        seo=state.seo,
                        contains_synthetic_media=state.compliance.contains_synthetic_media,
                        schedule_public=True,
                        made_for_kids=False,
                    )
                    state.status = "scheduled"
        except Exception as exc:
            state.status = "failed"
            state.error = str(exc)
            state.log("error", str(exc))

        self.store.save_job(state)
        return state

    def _select_segment(
        self, state: AgentState, total_duration: float, analytics_hint: str
    ) -> ClipCandidate:
        cap = 28.0 if state.source_kind == "clip" else self.settings.max_short_duration_sec
        max_len = min(cap, self.settings.max_short_duration_sec, total_duration)
        if total_duration <= max_len:
            return ClipCandidate(
                start_sec=0.0,
                end_sec=total_duration,
                hook_title=state.source_path.stem.replace("_", " ").title(),
                reason="Source already fits Shorts duration.",
                estimated_retention_score=85,
            )

        transcript_lines = "\n".join(
            f"[{s.start:.1f}-{s.end:.1f}] {s.text}" for s in state.transcript[:120]
        )
        system_prompt = (
            "You are a viral YouTube Shorts editor. Pick the single strongest self-contained "
            f"segment between 20 and {int(max_len)} seconds with a strong hook and clear payoff. "
            "Return JSON: start_sec (float), end_sec (float), hook_title (<= 45 chars), "
            "reason (short string), estimated_retention_score (int 0-100)."
        )
        user_prompt = (
            f"Total video duration: {total_duration:.1f}s\n"
            f"Channel insight: {analytics_hint}\n"
            f"Transcript:\n{transcript_lines}"
        )
        try:
            data = self.llm.chat_json(system_prompt, user_prompt, temperature=0.3)
            start_s = max(0.0, float(data.get("start_sec", 0.0)))
            end_s = min(total_duration, float(data.get("end_sec", start_s + max_len)))
            if end_s - start_s < 8.0 or end_s - start_s > self.settings.max_short_duration_sec:
                end_s = min(total_duration, start_s + max_len)
            return ClipCandidate(
                start_sec=start_s,
                end_sec=end_s,
                hook_title=str(data.get("hook_title", "Key Breakdown"))[:45],
                reason=str(data.get("reason", "High-retention moment")),
                estimated_retention_score=int(data.get("estimated_retention_score", 80)),
            )
        except LocalLLMError:
            return ClipCandidate(
                start_sec=0.0,
                end_sec=max_len,
                hook_title=state.source_path.stem.replace("_", " ").title()[:45],
                reason="Fallback opening segment",
                estimated_retention_score=70,
            )

    def _build_transform_plan(self, state: AgentState, job_id: str) -> TransformPlan:
        clip = state.selected_clip
        seg_text = " ".join(
            s.text
            for s in state.transcript
            if clip and s.end > clip.start_sec and s.start < clip.end_sec
        )

        if state.source_kind == "own":
            return TransformPlan(
                intro_hook_text=(clip.hook_title if clip else "")[:45],
                commentary_script="",
                outro_takeaway="",
                source_attribution="Original creator recording",
                contains_synthetic_media=self.settings.default_contains_synthetic_media,
            )

        # Safe default transformative workflow for clippings:
        # 3-part sequential sandwich (Intro hook WAV -> 100% original clip -> Outro reaction WAV)
        fallback_intro = "Bro really thought he'd get away with that play."
        fallback_outro = "Chat actually lost it. Was that fair or way too far?"

        system_prompt = build_clipper_commentary_prompt(include_segment_selection=False)
        user_prompt = (
            f"Clip transcript:\n{seg_text[:1500]}\n"
            f"Source credit: {state.source_attribution or 'Referenced source'}"
        )
        try:
            data = self.llm.chat_json(system_prompt, user_prompt, temperature=0.5)
            top_headline = format_top_headline(
                str(
                    data.get("top_headline")
                    or data.get("intro_hook_text")
                    or (clip.hook_title if clip else "Wait Until You See This")
                ),
                fallback=(clip.hook_title if clip else "Wait Until You See This"),
                max_chars=30,
                max_words=6,
            )
            raw_intro = str(data.get("intro_hook_speech", "")).strip()
            raw_outro = str(
                data.get("outro_commentary_speech") or data.get("outro_takeaway") or ""
            ).strip()
            synthetic_flag = bool(
                data.get("contains_synthetic_media", self.settings.default_contains_synthetic_media)
            )
        except LocalLLMError:
            top_headline = format_top_headline(
                clip.hook_title if clip else "Wait Until You See This",
                max_chars=30,
                max_words=6,
            )
            raw_intro = fallback_intro
            raw_outro = fallback_outro
            synthetic_flag = self.settings.default_contains_synthetic_media

        intro_speech = sanitize_clipper_line(
            raw_intro, min_words=6, max_words=9, fallback=fallback_intro
        )
        outro_speech = sanitize_clipper_line(
            raw_outro,
            min_words=8,
            max_words=12,
            fallback=fallback_outro,
            require_question=True,
        )

        intro_wav, intro_dur, outro_wav, outro_dur = synthesize_sandwich_audio(
            tts=self.tts,
            output_dir=self.settings.output_dir,
            job_id=job_id,
            intro_speech=intro_speech,
            outro_speech=outro_speech,
        )

        comm_dur = intro_dur + outro_dur
        if clip is not None and comm_dur > 0 and self.settings.min_clip_commentary_ratio > 0:
            max_allowed_main = (
                comm_dur / self.settings.min_clip_commentary_ratio
            ) - comm_dur - 0.6
            if max_allowed_main >= 12.0 and (clip.end_sec - clip.start_sec) > max_allowed_main:
                clip.end_sec = round(clip.start_sec + max_allowed_main, 2)

        full_script = f"{intro_speech} {outro_speech}".strip()
        return TransformPlan(
            intro_hook_text=top_headline,
            commentary_script=full_script,
            outro_takeaway=outro_speech,
            source_attribution=state.source_attribution,
            contains_synthetic_media=synthetic_flag,
            commentary_audio_path=intro_wav,
            commentary_duration_sec=round(intro_dur + outro_dur, 3),
            intro_hook_speech=intro_speech,
            outro_commentary_speech=outro_speech,
            intro_audio_path=intro_wav,
            intro_duration_sec=round(intro_dur, 3),
            outro_audio_path=outro_wav,
            outro_duration_sec=round(outro_dur, 3),
            main_clip_duration_sec=round((clip.end_sec - clip.start_sec) if clip else 0.0, 3),
        )
