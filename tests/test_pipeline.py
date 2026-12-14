"""Automated unit + FFmpeg dry-run integration tests for yt_shorts_agent."""

from __future__ import annotations

import json
import math
import struct
import subprocess
import sys
import types
import wave
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import pytest

from yt_agent.analytics_store import AnalyticsStore
from yt_agent.analytics_sync import YouTubeAnalyticsSync
from yt_agent.comedy_planner import ComedyEpisodePlanner, contains_forbidden_trope
from yt_agent.compliance_gate import MonetizationComplianceGate
from yt_agent.config import Settings
from yt_agent.llm_client import LocalLLMClient
from yt_agent.pipeline import YouTubeShortsAgent
from yt_agent.scene_generator import SceneImageGenerator
from yt_agent.seo_packager import (
    SEOPackager,
    compute_next_publish_slot_utc,
    format_shorts_title,
    format_streamer_shorts_title,
)
from yt_agent.state import (
    AgentState,
    KidsEpisodePlan,
    KidsScene,
    SEOPackage,
    TranscriptSegment,
    WordStamp,
)
from yt_agent.storybook_renderer import StorybookRenderer
from yt_agent.streamer_fetcher import (
    StreamerClipFetcher,
    StreamerVideoCandidate,
    cap_commentary_words,
    clamp_hype_segment,
    compute_download_window,
    format_top_headline,
    sanitize_clipper_line,
)
from yt_agent.transcriber import LocalTranscriber
from yt_agent.tts_engine import LocalTTSEngine
from yt_agent.video_editor import (
    ShortsVideoEditor,
    _escape_ffmpeg_filter_path,
    build_ass_subtitles,
    probe_video_dimensions,
    resolve_ffmpeg_bin,
)
from yt_agent.youtube_uploader import build_insert_body


def _make_synthetic_video(path: Path, duration_sec: float = 5.0) -> Path:
    """Generates a real 1280x720 MP4 with a 440Hz sine audio track via FFmpeg."""
    ff = resolve_ffmpeg_bin()
    cmd = [
        ff,
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"testsrc=duration={duration_sec}:size=1280x720:rate=30",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=440:duration={duration_sec}",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        str(path),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return path


def _make_wav(path: Path, duration_sec: float = 3.0, rate: int = 16000) -> float:
    n_samples = int(duration_sec * rate)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        frames = bytearray()
        for i in range(n_samples):
            val = int(8000 * math.sin(2.0 * math.pi * 220.0 * i / rate))
            frames.extend(struct.pack("<h", val))
        wf.writeframes(bytes(frames))
    return duration_sec


class FakeLLM:
    def __init__(
        self,
        originality_score: int = 88,
        policy_risks: Optional[List[str]] = None,
        requires_synthetic: bool = False,
    ):
        self.originality_score = originality_score
        self.policy_risks = policy_risks or []
        self.requires_synthetic = requires_synthetic

    def unload_model(self) -> bool:
        return True

    def chat_json(self, system_prompt: str, user_prompt: str, temperature=None) -> Dict:
        sp = system_prompt.lower()
        if "reaction clipper" in sp or "reaction editor" in sp:
            return {
                "start_sec": 0.0,
                "end_sec": 6.0,
                "hook_title": "STREAM CHAOS MOMENT",
                "reason": "Peak streamer reaction",
                "estimated_retention_score": 90,
                "top_headline": "Unreal Stream Moment",
                "intro_hook_speech": "Bro really didn't see what was coming next.",
                "outro_commentary_speech": (
                    "Chat actually lost it there. Would you have clipped that?"
                ),
                "contains_synthetic_media": self.requires_synthetic,
            }
        if "growth strategist" in sp:
            return {
                "title": "Why Transformative Commentary Saves Your Shorts Channel #Shorts",
                "description": "Quick breakdown of why original voiceover matters for YPP.",
                "tags": ["YouTubeShorts", "AIAutomation", "CreatorEconomy"],
            }
        if "policy reviewer" in sp:
            return {
                "originality_score": self.originality_score,
                "requires_synthetic_disclosure": self.requires_synthetic,
                "policy_risks": self.policy_risks,
            }
        return {}


class FakeTranscriber:
    def transcribe(self, media_path: Path) -> List[TranscriptSegment]:
        return [
            TranscriptSegment(
                start=0.2,
                end=4.5,
                text="Local agents can automate editing while keeping quality high.",
                words=[
                    WordStamp("Local", 0.2, 0.7),
                    WordStamp("agents", 0.7, 1.2),
                    WordStamp("can", 1.2, 1.6),
                    WordStamp("automate", 1.6, 2.3),
                    WordStamp("editing", 2.3, 3.0),
                    WordStamp("with", 3.0, 3.5),
                    WordStamp("high", 3.5, 4.0),
                    WordStamp("quality.", 4.0, 4.5),
                ],
            )
        ]


class FakeTTS:
    def __init__(self, duration_sec: float = 3.0):
        self.duration_sec = duration_sec

    def synthesize(self, text: str, output_wav: Path) -> Optional[float]:
        return _make_wav(output_wav, duration_sec=self.duration_sec)


def test_publish_slot_scheduler_skips_taken_slots():
    now = datetime(2026, 12, 2, 5, 0, 0, tzinfo=timezone.utc)  # 10:30 +05:30
    slot1 = compute_next_publish_slot_utc(
        slots_local=["11:00", "17:30"],
        tz_offset="+05:30",
        already_scheduled_utc=[],
        now_utc=now,
        min_lead_minutes=20,
    )
    assert slot1 == "2026-12-02T05:30:00Z"  # 11:00 IST

    slot2 = compute_next_publish_slot_utc(
        slots_local=["11:00", "17:30"],
        tz_offset="+05:30",
        already_scheduled_utc=[slot1],
        now_utc=now,
        min_lead_minutes=20,
    )
    assert slot2 == "2026-12-02T12:00:00Z"  # 17:30 IST


def test_youtube_insert_body_scheduled_public():
    seo = SEOPackage(
        title="Test Short #Shorts",
        description="Breakdown",
        tags=["Shorts", "AI"],
        category_id="28",
        default_language="en",
        scheduled_publish_at_utc="2026-12-03T12:00:00Z",
    )
    body = build_insert_body(seo, contains_synthetic_media=True, schedule_public=True)
    assert body["status"]["privacyStatus"] == "private"
    assert body["status"]["publishAt"] == "2026-12-03T12:00:00Z"
    assert body["status"]["containsSyntheticMedia"] is True
    assert body["status"]["selfDeclaredMadeForKids"] is False

    kids_body = build_insert_body(
        seo,
        contains_synthetic_media=False,
        schedule_public=True,
        made_for_kids=True,
    )
    assert kids_body["status"]["privacyStatus"] == "private"
    assert kids_body["status"]["publishAt"] == "2026-12-03T12:00:00Z"
    assert kids_body["status"]["selfDeclaredMadeForKids"] is True


def test_escape_ffmpeg_filter_path_and_ass_karaoke_safe_zone(tmp_path: Path):
    sample_path = tmp_path / "sub'title.ass"
    escaped = _escape_ffmpeg_filter_path(sample_path)
    assert "\\" not in escaped.replace(r"\:", "").replace(r"\'", "")
    if ":" in str(sample_path.resolve()):
        assert r"\:" in escaped

    segs = [
        TranscriptSegment(
            start=0.0,
            end=4.0,
            text="One two three four five six",
            words=[
                WordStamp("One", 0.1, 0.5),
                WordStamp("two", 0.5, 1.0),
                WordStamp("three", 1.0, 1.5),
                WordStamp("four", 1.5, 2.0),
                WordStamp("five", 2.0, 2.5),
                WordStamp("six", 3.5, 4.0),  # beyond clip_end=3.0
            ],
        )
    ]
    ass_file = build_ass_subtitles(
        segments=segs,
        clip_start=0.0,
        clip_end=3.0,
        hook_banner="Unreal Stream Moment",
        out_ass=tmp_path / "captions.ass",
    )
    content = ass_file.read_text(encoding="utf-8")
    # Shorts safe zone + bold outline + top banner style
    assert "Style: Caption,Arial,68,&H00FFFFFF,&H0000FFFF" in content
    assert ",6,2,2,100,120,420,1" in content
    assert "Style: Banner,Arial,48," in content
    assert ",80,80,160,1" in content
    # 2-3 word karaoke burst active highlights
    assert r"{\c&H0000FFFF&}One{\c&H00FFFFFF&} two three" in content
    assert r"One {\c&H0000FFFF&}two{\c&H00FFFFFF&} three" in content
    assert r"One two {\c&H0000FFFF&}three{\c&H00FFFFFF&}" in content
    assert r"{\c&H0000FFFF&}four{\c&H00FFFFFF&} five" in content
    assert "six" not in content


def test_llm_extract_json_handles_fences_and_nested_objects():
    raw = 'Here is the plan:\n```json\n{"a": 1, "nested": {"ok": true}}\n```\nThanks!'
    parsed = LocalLLMClient._extract_json(raw)
    assert parsed == {"a": 1, "nested": {"ok": True}}


def test_transcriber_releases_vram_and_falls_back_to_cpu(monkeypatch, tmp_path: Path):
    calls: List[tuple[str, str]] = []
    empty_cache_calls = 0

    class DummyWord:
        def __init__(self, word: str, start: float, end: float):
            self.word = word
            self.start = start
            self.end = end

    class DummySeg:
        def __init__(self):
            self.start = 0.0
            self.end = 1.2
            self.text = "Hello world"
            self.words = [DummyWord("Hello", 0.0, 0.5), DummyWord("world", 0.5, 1.2)]

    class DummyWhisperModel:
        def __init__(self, model_name: str, device: str, compute_type: str):
            calls.append((device, compute_type))
            if device == "cuda":
                raise RuntimeError("Simulated CUDA OOM")

        def transcribe(self, *_args, **_kwargs):
            return iter([DummySeg()]), None

    fake_fw = types.ModuleType("faster_whisper")
    fake_fw.WhisperModel = DummyWhisperModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_fw)

    import torch

    def fake_empty_cache():
        nonlocal empty_cache_calls
        empty_cache_calls += 1

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", fake_empty_cache)

    settings = Settings(whisper_model="small", whisper_device="cuda", whisper_compute_type="int8_float16")
    transcriber = LocalTranscriber(settings)
    assert not hasattr(transcriber, "_model")

    segments = transcriber.transcribe(tmp_path / "dummy.mp4")
    assert calls == [("cuda", "int8_float16"), ("cpu", "int8")]
    assert len(segments) == 1 and segments[0].text == "Hello world"
    assert empty_cache_calls >= 2
    assert not hasattr(transcriber, "_model")


def test_tts_none_and_piper_fallback_to_pyttsx3(monkeypatch, tmp_path: Path):
    none_engine = LocalTTSEngine(Settings(tts_backend="none"))
    assert none_engine.synthesize("hello", tmp_path / "a.wav") is None

    fallback_settings = Settings(
        tts_backend="piper",
        piper_bin="nonexistent_piper_bin_xyz",
        piper_model_path=str(tmp_path / "missing.onnx"),
    )
    engine = LocalTTSEngine(fallback_settings)
    monkeypatch.setattr(
        LocalTTSEngine,
        "_synthesize_pyttsx3",
        staticmethod(lambda _txt, out: _make_wav(out, duration_sec=1.5)),
    )
    dur = engine.synthesize("Fallback commentary", tmp_path / "out.wav")
    assert dur == pytest.approx(1.5, rel=0.01)


def test_edge_tts_fallback_to_piper_and_cliche_sanitizer(monkeypatch, tmp_path: Path):
    fake_piper = tmp_path / "piper.exe"
    fake_piper.write_bytes(b"stub")
    fake_model = tmp_path / "voice.onnx"
    fake_model.write_bytes(b"stub")

    edge_settings = Settings(
        tts_backend="edge",
        edge_tts_voice="en-US-AndrewMultilingualNeural",
        edge_tts_rate="+8%",
        piper_bin=str(fake_piper),
        piper_model_path=str(fake_model),
    )
    engine = LocalTTSEngine(edge_settings)

    def _offline_edge(self, _txt: str, _out: Path) -> float:
        raise ConnectionError("Simulated offline network")

    monkeypatch.setattr(LocalTTSEngine, "_synthesize_edge", _offline_edge)
    monkeypatch.setattr(
        LocalTTSEngine,
        "_synthesize_piper",
        lambda self, _exe, _txt, out: _make_wav(out, duration_sec=2.1),
    )
    dur = engine.synthesize("Bro really thought he'd pull that off.", tmp_path / "edge_fb.wav")
    assert dur == pytest.approx(2.1, rel=0.01)
    assert engine.last_backend_used == "piper"

    # Anti-cliché sanitizer & Title-Case headline formatter
    bad = "Here is why this moment matters in this clip. Follow for more!"
    fb_intro = "Bro really didn't think chat would clip that."
    cleaned = sanitize_clipper_line(bad, min_words=6, max_words=10, fallback=fb_intro)
    assert cleaned == fb_intro
    headline = format_top_headline("THIS ALL CAPS HEADLINE IS WAY TOO LONG FOR SHORTS", max_chars=32)
    assert len(headline) <= 32
    assert not headline.isupper()


def test_compliance_gate_blocks_over_duration_and_flags_synthetic(tmp_path: Path):
    settings = Settings(max_short_duration_sec=58.0, min_compliance_score=75)
    gate = MonetizationComplianceGate(
        settings=settings,
        llm=FakeLLM(originality_score=92, requires_synthetic=True),
    )
    state = AgentState(
        job_id="own_test",
        source_path=tmp_path / "own.mp4",
        source_kind="own",
        rendered_duration_sec=61.0,
    )
    report = gate.evaluate(state, recent_titles=[], candidate_title="Unique Title #Shorts")
    assert report.passed is False
    assert report.contains_synthetic_media is True
    assert any("exceeds Shorts cap" in r for r in report.reasons)


def test_end_to_end_clip_dry_run_renders_9x16_and_passes_compliance(tmp_path: Path):
    src = _make_synthetic_video(tmp_path / "source_clip.mp4", duration_sec=5.0)
    settings = Settings(
        own_input_dir=tmp_path / "own",
        clip_input_dir=tmp_path / "clips",
        output_dir=tmp_path / "out",
        quarantine_dir=tmp_path / "quarantine",
        db_path=tmp_path / "state.db",
        youtube_client_secrets=tmp_path / "oauth" / "client_secrets.json",
        youtube_token_path=tmp_path / "oauth" / "token.json",
        video_codec="auto",
    )
    agent = YouTubeShortsAgent(
        settings=settings,
        llm=FakeLLM(originality_score=90),
        transcriber=FakeTranscriber(),
        tts=FakeTTS(duration_sec=3.0),
    )
    state = agent.run_job(
        source_path=src,
        source_kind="clip",
        source_attribution="Tech Talk Ep. 42",
        dry_run=True,
    )
    assert state.status == "dry_run_scheduled"
    assert state.compliance is not None and state.compliance.passed is True
    assert state.compliance.transformative_ratio >= 0.35
    assert state.rendered_video_path is not None and state.rendered_video_path.exists()
    assert probe_video_dimensions(state.rendered_video_path) == (1080, 1920)
    assert state.rendered_duration_sec <= 58.0
    assert state.seo is not None and "#Shorts" in state.seo.title
    assert "Tech Talk Ep. 42" in state.seo.description

    # Verify SQLite persistence
    store = AnalyticsStore(settings.db_path)
    jobs = store.list_jobs()
    assert len(jobs) == 1
    assert jobs[0]["status"] == "dry_run_scheduled"


def test_end_to_end_own_dry_run_renders_with_libx264(tmp_path: Path):
    src = _make_synthetic_video(tmp_path / "creator_own.mp4", duration_sec=4.0)
    settings = Settings(
        own_input_dir=tmp_path / "own",
        clip_input_dir=tmp_path / "clips",
        output_dir=tmp_path / "out",
        quarantine_dir=tmp_path / "quarantine",
        db_path=tmp_path / "state.db",
        youtube_client_secrets=tmp_path / "oauth" / "client_secrets.json",
        youtube_token_path=tmp_path / "oauth" / "token.json",
        video_codec="libx264",
    )
    agent = YouTubeShortsAgent(
        settings=settings,
        llm=FakeLLM(originality_score=95),
        transcriber=FakeTranscriber(),
        tts=FakeTTS(duration_sec=0.0),
        editor=ShortsVideoEditor(video_codec="libx264"),
    )
    state = agent.run_job(source_path=src, source_kind="own", dry_run=True)
    assert state.status == "dry_run_scheduled"
    assert state.rendered_video_path is not None and state.rendered_video_path.exists()
    assert probe_video_dimensions(state.rendered_video_path) == (1080, 1920)


def test_compliance_gate_quarantines_untransformed_clip(tmp_path: Path):
    src = _make_synthetic_video(tmp_path / "raw_clip.mp4", duration_sec=5.0)
    settings = Settings(
        own_input_dir=tmp_path / "own",
        clip_input_dir=tmp_path / "clips",
        output_dir=tmp_path / "out",
        quarantine_dir=tmp_path / "quarantine",
        db_path=tmp_path / "state.db",
        youtube_client_secrets=tmp_path / "oauth" / "client_secrets.json",
        youtube_token_path=tmp_path / "oauth" / "token.json",
        min_clip_commentary_ratio=0.50,
    )
    # Very short commentary (0.5s on a 5s clip = 0.10 ratio -> must quarantine!)
    agent = YouTubeShortsAgent(
        settings=settings,
        llm=FakeLLM(originality_score=85),
        transcriber=FakeTranscriber(),
        tts=FakeTTS(duration_sec=0.5),
    )
    state = agent.run_job(source_path=src, source_kind="clip", dry_run=True)
    assert state.status == "quarantined"
    assert state.compliance is not None and state.compliance.passed is False
    assert state.rendered_video_path is not None
    assert state.rendered_video_path.parent == settings.quarantine_dir


def test_kids_compliance_gate_passes_educational_and_blocks_unsafe(tmp_path: Path):
    settings = Settings(max_short_duration_sec=58.0, min_compliance_score=75)
    gate = MonetizationComplianceGate(
        settings=settings,
        llm=FakeLLM(originality_score=93),
    )

    good_scenes = [
        KidsScene(
            scene_id=i,
            narration=f"Milo discovers how octopuses use color cells to stay safe in scene {i}.",
            visual_prompt="Milo red panda undersea",
            camera_motion="zoom_in",
        )
        for i in range(1, 7)
    ]
    good_state = AgentState(
        job_id="kids_good",
        source_path=tmp_path / "character_bible.json",
        source_kind="kids_ai",
        episode_genre="fun_fact",
        rendered_duration_sec=36.0,
        kids_plan=KidsEpisodePlan(
            topic="How Octopuses Change Color",
            genre="fun_fact",
            title_idea="How Octopuses Change Color #Shorts",
            learning_takeaway="Octopuses use chromatophore skin cells to blend into coral reefs.",
            intro_hook_text="OCEAN COLOR MAGIC!",
            scenes=good_scenes,
        ),
    )
    good_report = gate.evaluate_kids_episode(
        good_state,
        recent_titles=["Why Saturn Has Ice Rings #Shorts"],
        candidate_title="How Octopuses Change Color #Shorts",
    )
    assert good_report.passed is True
    assert good_state.made_for_kids is True

    # Unsafe promotional/scary episode must be blocked
    bad_scenes = [
        KidsScene(
            scene_id=i,
            narration="Buy now for our scary prank unboxing giveaway toy!",
            visual_prompt="dark room",
        )
        for i in range(1, 7)
    ]
    bad_state = AgentState(
        job_id="kids_bad",
        source_path=tmp_path / "character_bible.json",
        source_kind="kids_ai",
        episode_genre="story",
        rendered_duration_sec=30.0,
        kids_plan=KidsEpisodePlan(
            topic="Scary Toy Prank",
            genre="story",
            title_idea="Scary Toy Prank Unboxing #Shorts",
            learning_takeaway="",
            intro_hook_text="SCARY PRANK",
            scenes=bad_scenes,
        ),
    )
    bad_report = gate.evaluate_kids_episode(
        bad_state,
        recent_titles=[],
        candidate_title="Scary Toy Prank Unboxing #Shorts",
    )
    assert bad_report.passed is False
    assert bad_state.made_for_kids is True
    assert any("Kids safety/commercial" in r for r in bad_report.reasons)


def test_storybook_renderer_real_ffmpeg_ken_burns_and_duration_alignment(tmp_path: Path):
    from PIL import Image

    settings = Settings(
        output_dir=tmp_path / "out",
        quarantine_dir=tmp_path / "quarantine",
        db_path=tmp_path / "state.db",
        bgm_dir=tmp_path / "bgm_none",
        youtube_client_secrets=tmp_path / "oauth" / "client_secrets.json",
        youtube_token_path=tmp_path / "oauth" / "token.json",
        video_codec="libx264",
    )
    scenes = []
    colors = [(240, 120, 80), (80, 180, 240), (130, 220, 120)]
    motions = ["zoom_in", "pan_right", "zoom_out"]
    for idx in range(1, 4):
        png_path = tmp_path / f"scene_{idx}.png"
        Image.new("RGB", (576, 1024), color=colors[idx - 1]).save(png_path, format="PNG")
        scenes.append(
            KidsScene(
                scene_id=idx,
                narration=f"Milo explores bright nature wonder number {idx} with glowing Pip.",
                visual_prompt="Milo in forest",
                camera_motion=motions[idx - 1],  # type: ignore[arg-type]
                image_path=png_path,
            )
        )

    plan = KidsEpisodePlan(
        topic="Three Nature Wonders",
        genre="fun_fact",
        title_idea="Three Nature Wonders #Shorts",
        learning_takeaway="Nature is full of bright colors.",
        intro_hook_text="NATURE WONDERS!",
        scenes=scenes,
    )
    renderer = StorybookRenderer(
        settings=settings,
        tts=FakeTTS(duration_sec=2.0),  # type: ignore[arg-type]
        transcriber=FakeTranscriber(),  # type: ignore[arg-type]
    )
    est_dur = renderer.synthesize_scene_audio(plan, tmp_path / "audio", "kids_test")
    # 3 scenes * (2.0 + 0.35) - 2 * 0.25 xfade = 7.05 - 0.50 = 6.55s
    assert est_dur == pytest.approx(6.55, abs=0.05)

    out_mp4 = tmp_path / "out" / "kids_test_short.mp4"
    final_dur, segs = renderer.render_episode(plan, out_mp4, "kids_test")
    assert out_mp4.exists()
    assert probe_video_dimensions(out_mp4) == (1080, 1920)
    assert final_dur == pytest.approx(est_dur, abs=0.35)
    assert len(segs) == 1


def test_analytics_sync_parses_reports_query_and_builds_guidance(tmp_path: Path):
    settings = Settings(
        db_path=tmp_path / "state.db",
        youtube_client_secrets=tmp_path / "oauth" / "client_secrets.json",
        youtube_token_path=tmp_path / "oauth" / "token_comedy.json",
    )
    store = AnalyticsStore(settings.db_path)

    for vid, title in (
        ("v1", "Zippy Pitches Wi-Fi Chai #Shorts"),
        ("v2", "Slo Sleeps In Pitch Room #Shorts"),
        ("v3", "Rani Bot Counter Twist #Shorts"),
        ("v4", "Slow Intro Experiment #Shorts"),
    ):
        store.save_job(
            AgentState(
                job_id=f"job_{vid}",
                source_path=tmp_path / "comedy_bible.json",
                source_kind="comedy_ai",
                profile="comedy",
                youtube_video_id=vid,
                seo=SEOPackage(title=title, description="d", tags=[], category_id="23", default_language="en"),
                status="scheduled",
            )
        )

    class FakeAnalyticsService:
        def reports(self):
            return self

        def query(self, **_kwargs):
            return self

        def execute(self):
            return {
                "columnHeaders": [
                    {"name": "video"},
                    {"name": "views"},
                    {"name": "likes"},
                    {"name": "averageViewDuration"},
                    {"name": "averageViewPercentage"},
                ],
                "rows": [
                    ["v1", 12500, 900, 34.2, 108.5],
                    ["v2", 8400, 610, 29.0, 95.0],
                    ["v3", 5200, 320, 26.5, 88.2],
                    ["v4", 410, 12, 9.1, 38.0],
                ],
            }

    sync = YouTubeAnalyticsSync(settings=settings, store=store)
    count = sync.sync_channel_metrics(days=28, service=FakeAnalyticsService())
    assert count == 4

    guidance = sync.build_retention_guidance(profile="comedy")
    assert "Zippy Pitches Wi-Fi Chai" in guidance
    assert "108.5% avg retention" in guidance
    assert "Slow Intro Experiment" in guidance


def test_seo_packager_places_shorts_at_end_of_titles(tmp_path: Path):
    assert format_shorts_title("#Shorts Why Saturn Has Rings") == "Why Saturn Has Rings #Shorts"
    assert format_shorts_title("Judge Jumbo Twist #shorts") == "Judge Jumbo Twist #Shorts"

    class PrefixTitleLLM:
        def chat_json(self, *_args, **_kwargs):
            return {
                "title": "#Shorts Judge Jumbo Offers Two Peanuts",
                "description": "Hilarious jungle pitch!",
                "tags": ["Comedy", "Shorts"],
            }

    settings = Settings(db_path=tmp_path / "state.db")
    packager = SEOPackager(settings=settings, llm=PrefixTitleLLM())  # type: ignore[arg-type]
    st = AgentState(
        job_id="com_1",
        source_path=tmp_path / "comedy_bible.json",
        source_kind="comedy_ai",
        kids_plan=KidsEpisodePlan(
            topic="Zero-Gravity Chai",
            genre="comedy",
            title_idea="Zero-Gravity Chai",
            learning_takeaway="Two peanuts for 90% equity.",
            intro_hook_text="CHAI STARTUP!",
            scenes=[],
        ),
    )
    seo = packager.build_comedy_package(st, analytics_hint="", already_scheduled_utc=[])
    assert seo.title.endswith(" #Shorts")
    assert not seo.title.startswith("#Shorts")


def test_streamer_fetcher_dedup_word_pacing_and_compliance(tmp_path: Path):
    settings = Settings(
        db_path=tmp_path / "state.db",
        output_dir=tmp_path / "out",
        quarantine_dir=tmp_path / "quarantine",
        streamers_path=Path("streamers.json"),
        profiles_path=Path("profiles.json"),
        youtube_client_secrets=tmp_path / "oauth" / "client_secrets.json",
        youtube_token_path=tmp_path / "oauth" / "token_streamers.json",
    )
    settings.apply_profile("streamers")
    assert settings.default_made_for_kids is False
    assert settings.youtube_token_path.name == "token_streamers.json"

    store = AnalyticsStore(settings.db_path)
    store.mark_source_processed("https://www.youtube.com/watch?v=already123", "IShowSpeed")
    fetcher = StreamerClipFetcher(settings=settings, store=store)

    class FakeProc:
        def __init__(self, lines):
            self.returncode = 0
            self.stdout = ("\n".join(lines)).encode("utf-8")

    fake_lines = [
        json.dumps({"id": "already123", "title": "Old clip", "duration": 180}),
        json.dumps({"id": "fresh999", "title": "IShowSpeed Backflip Reaction", "duration": 240}),
    ]
    cands = fetcher.discover_candidates(
        streamer_name="IShowSpeed",
        runner=lambda *_a, **_kw: FakeProc(fake_lines),
    )
    assert len(cands) == 1
    assert cands[0].video_id == "fresh999"

    # Pacing cap: 25s * 1.8 = 45 words max
    long_text = " ".join(["word"] * 90)
    capped = cap_commentary_words(long_text, clip_duration_sec=25.0)
    assert len(capped.split()) <= 45

    # Compliance enforces made_for_kids=False on streamer clip
    src = _make_synthetic_video(tmp_path / "streamer_src.mp4", duration_sec=6.0)
    agent = YouTubeShortsAgent(
        settings=settings,
        llm=FakeLLM(originality_score=91),  # type: ignore[arg-type]
        transcriber=FakeTranscriber(),  # type: ignore[arg-type]
        tts=FakeTTS(duration_sec=3.2),  # type: ignore[arg-type]
    )
    state = agent.run_job(
        source_path=src,
        source_kind="clip",
        source_attribution="Original stream moment by IShowSpeed",
        dry_run=True,
    )
    assert state.made_for_kids is False
    assert state.compliance is not None and state.compliance.passed is True
    assert state.seo is not None and "IShowSpeed" in state.seo.description


def test_comedy_planner_original_3beat_skit_and_profile_isolation(tmp_path: Path):
    settings = Settings(
        db_path=tmp_path / "state.db",
        comedy_bible_path=Path("comedy_bible.json"),
        profiles_path=Path("profiles.json"),
        youtube_client_secrets=tmp_path / "oauth" / "client_secrets.json",
        youtube_token_path=tmp_path / "oauth" / "token_comedy.json",
    )
    settings.apply_profile("comedy")
    assert settings.default_made_for_kids is False

    class FakeComedyLLM:
        def chat_json(self, system_prompt: str, user_prompt: str, temperature=None):
            if "policy reviewer" in system_prompt.lower():
                return {"originality_score": 92, "requires_synthetic_disclosure": False, "policy_risks": []}
            return {
                "title_idea": "Zippy's Wi-Fi Chai Pitch",
                "punchline": "Jumbo offers two peanuts for ninety percent equity.",
                "intro_hook_text": "WIFI CHAI STARTUP?!",
                "scenes": [
                    {
                        "scene_id": i,
                        "character": "jumbo" if i in (1, 4, 6, 7) else "zippy",
                        "narration": f"Scene {i} quick jungle startup pitch joke with Jumbo and Zippy reacting fast.",
                        "visual_description": "colorful startup studio reaction",
                        "camera_motion": "zoom_in" if i == 7 else "pan_right",
                    }
                    for i in range(1, 8)
                ],
            }

    planner = ComedyEpisodePlanner(settings=settings, llm=FakeComedyLLM())  # type: ignore[arg-type]
    plan = planner.build_plan(recent_titles=[], retention_guidance="Keep punchlines sharp.")
    assert len(plan.scenes) >= 7
    assert plan.genre == "comedy"
    assert plan.scenes[-1].camera_motion == "zoom_in"

    full_text = f"{plan.title_idea} " + " ".join(
        f"{s.narration} {s.visual_prompt}" for s in plan.scenes
    )
    assert contains_forbidden_trope(full_text) is None

    gate = MonetizationComplianceGate(settings=settings, llm=FakeComedyLLM())  # type: ignore[arg-type]
    st = AgentState(
        job_id="comedy_unit",
        source_path=Path("comedy_bible.json"),
        source_kind="comedy_ai",
        profile="comedy",
        episode_genre="comedy",
        rendered_duration_sec=36.0,
        kids_plan=plan,
    )
    report = gate.evaluate_comedy_episode(st, recent_titles=[], candidate_title="Zippy's Wi-Fi Chai Pitch #Shorts")
    assert report.passed is True
    assert st.made_for_kids is False

    # Profile isolation check: cannot run comedy on kids profile
    kids_settings = Settings(
        db_path=tmp_path / "kids.db",
        profiles_path=Path("profiles.json"),
        youtube_client_secrets=tmp_path / "oauth" / "client_secrets.json",
    )
    kids_settings.apply_profile("kids")
    kids_agent = YouTubeShortsAgent(settings=kids_settings)
    with pytest.raises(ValueError, match="Profile isolation blocked"):
        kids_agent.run_comedy_generation(dry_run=True)


def test_streamer_rotation_multi_url_and_upcoming_filter(tmp_path: Path):
    cfg_path = tmp_path / "streamers.json"
    cfg_path.write_text(
        json.dumps(
            {
                "max_video_age_days": 21,
                "playlist_scan_limit": 5,
                "streamers": [
                    {
                        "name": "IShowSpeed",
                        "channel_urls": [
                            "https://www.youtube.com/@IShowSpeed/streams",
                            "https://www.youtube.com/@IShowSpeed/videos",
                        ],
                    },
                    {
                        "name": "N3on",
                        "channel_urls": ["https://www.youtube.com/@N3on/streams"],
                    },
                    {
                        "name": "Kai Cenat",
                        "channel_urls": ["https://www.twitch.tv/kaicenat/videos?filter=archives&sort=time"],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    settings = Settings(db_path=tmp_path / "state.db", streamers_path=cfg_path)
    store = AnalyticsStore(settings.db_path)
    # Mark IShowSpeed as already clipped recently so N3on & Kai Cenat rotate ahead
    store.mark_source_processed("https://www.youtube.com/watch?v=old_speed", "IShowSpeed")
    fetcher = StreamerClipFetcher(settings=settings, store=store)

    class FakeProc:
        def __init__(self, lines):
            self.returncode = 0
            self.stdout = ("\n".join(lines)).encode("utf-8")
            self.stderr = b""

    def fake_runner(cmd, **_kw):
        url = cmd[-1]
        if "IShowSpeed/streams" in url:
            return FakeProc(
                [
                    json.dumps({"id": "upcoming1", "title": "ASIA TOUR", "live_status": "is_upcoming"}),
                    json.dumps({"id": "live1", "title": "LIVE NOW", "live_status": "is_live"}),
                    json.dumps({"id": "speed_vod1", "title": "GTA 6 Stream", "duration": 18000, "live_status": "was_live"}),
                ]
            )
        if "N3on/streams" in url:
            return FakeProc(
                [
                    json.dumps({"id": "neon_vod1", "title": "IRL Stream", "duration": 14000, "live_status": "was_live"}),
                    json.dumps({"id": "neon_vod2", "title": "Late Stream", "duration": 9000, "live_status": "was_live"}),
                ]
            )
        if "twitch.tv/kaicenat" in url:
            return FakeProc(
                [
                    json.dumps({"id": "v2945762", "webpage_url": "https://www.twitch.tv/videos/2945762", "title": "Kai VOD", "duration": 20312}),
                ]
            )
        return FakeProc([])

    cands = fetcher.discover_candidates(runner=fake_runner)
    creators_order = [c.creator for c in cands]
    # Never-clipped N3on & Kai Cenat come first round-robin, then IShowSpeed, skipping upcoming/live
    assert creators_order[:3] == ["N3on", "Kai Cenat", "IShowSpeed"]
    assert all(c.video_id not in ("upcoming1", "live1") for c in cands)


def test_compute_download_window_heatmap_and_no_heatmap():
    # Full download when within max_full_dur
    assert compute_download_window(duration_sec=180.0, slice_sec=240, max_full_dur=360.0) is None

    # Heatmap selects peak outside first 20s and centers 240s window around it
    heatmap = [
        {"start_time": 0.0, "end_time": 15.0, "value": 0.99},  # intro spike ignored
        {"start_time": 11760.0, "end_time": 11920.0, "value": 1.0},  # mid=11840
    ]
    win = compute_download_window(
        duration_sec=17550.0, slice_sec=240, max_full_dur=360.0, video_id="v1", heatmap=heatmap
    )
    assert win == (11720, 11960)

    # Without heatmap, skips intro (>= 12% into VOD) and stays within duration
    no_hm = compute_download_window(
        duration_sec=20000.0, slice_sec=240, max_full_dur=360.0, video_id="twitch_vod_1", heatmap=None
    )
    assert no_hm is not None
    assert no_hm[0] >= 2400
    assert no_hm[1] - no_hm[0] == 240
    assert no_hm[1] <= 20000


def test_run_streamer_batch_rotates_and_falls_back_on_error(tmp_path: Path):
    vod_neon = _make_synthetic_video(tmp_path / "neon.mp4", duration_sec=6.0)
    vod_kai = _make_synthetic_video(tmp_path / "kai.mp4", duration_sec=6.0)

    settings = Settings(
        db_path=tmp_path / "state.db",
        output_dir=tmp_path / "out",
        quarantine_dir=tmp_path / "quarantine",
        streamers_input_dir=tmp_path / "streamers_in",
        streamers_path=Path("streamers.json"),
        profiles_path=Path("profiles.json"),
        youtube_client_secrets=tmp_path / "oauth" / "client_secrets.json",
    )
    settings.apply_profile("streamers")
    store = AnalyticsStore(settings.db_path)

    class FakeFetcher(StreamerClipFetcher):
        def discover_candidates(self, streamer_name: str = "", runner=None):
            return [
                StreamerVideoCandidate("N3on", "age_bad", "Age Gated", "https://youtube.com/watch?v=age_bad", 5000.0, "N3on"),
                StreamerVideoCandidate("Kai Cenat", "kai1", "Kai Stream", "https://twitch.tv/videos/kai1", 12000.0, "Kai Cenat"),
                StreamerVideoCandidate("N3on", "neon1", "N3on Stream", "https://kick.com/n3on/videos/neon1", 9000.0, "N3on"),
            ]

        def inspect_candidate_metadata(self, candidate, runner=None):
            if candidate.video_id == "age_bad":
                raise RuntimeError("Sign in to confirm your age")
            return {"duration": candidate.duration_sec}

        def download_bounded_clip(self, candidate, metadata=None):
            return vod_kai if candidate.creator == "Kai Cenat" else vod_neon

    class BatchLLM(FakeLLM):
        def __init__(self):
            super().__init__(originality_score=92)
            self._idx = 0

        def chat_json(self, system_prompt: str, user_prompt: str, temperature=None):
            res = super().chat_json(system_prompt, user_prompt, temperature=temperature)
            if "growth strategist" in system_prompt.lower():
                self._idx += 1
                res["title"] = (
                    f"Kai Cenat Wild Stream Moment #{self._idx} #Shorts"
                    if self._idx == 1
                    else f"N3on Unbelievable Kick Stream Twist #{self._idx} #Shorts"
                )
            return res

    fetcher = FakeFetcher(settings=settings, store=store)
    agent = YouTubeShortsAgent(
        settings=settings,
        llm=BatchLLM(),  # type: ignore[arg-type]
        transcriber=FakeTranscriber(),  # type: ignore[arg-type]
        tts=FakeTTS(duration_sec=3.2),  # type: ignore[arg-type]
        store=store,
        streamer_fetcher=fetcher,
    )
    results = agent.run_streamer_batch(count=2, dry_run=True)
    assert len(results) == 2
    assert all(r.status == "dry_run_scheduled" for r in results)
    assert store.is_source_processed("https://youtube.com/watch?v=age_bad")
    assert store.is_source_processed("https://twitch.tv/videos/kai1")
    assert store.is_source_processed("https://kick.com/n3on/videos/neon1")


def test_dashboard_api_autopilot_persistence_and_path_traversal_guard(tmp_path: Path):
    from fastapi.testclient import TestClient
    from yt_agent.web_app import create_app

    out_dir = tmp_path / "rendered"
    quar_dir = tmp_path / "quarantine"
    out_dir.mkdir(parents=True, exist_ok=True)
    quar_dir.mkdir(parents=True, exist_ok=True)
    sample_mp4 = _make_synthetic_video(out_dir / "sample_short.mp4", duration_sec=2.0)

    settings = Settings(
        db_path=tmp_path / "state.db",
        output_dir=out_dir,
        quarantine_dir=quar_dir,
        own_input_dir=tmp_path / "own",
        clip_input_dir=tmp_path / "clips",
        streamers_input_dir=tmp_path / "streamers_in",
        streamers_path=Path("streamers.json"),
        profiles_path=Path("profiles.json"),
        youtube_client_secrets=tmp_path / "oauth" / "client_secrets.json",
        youtube_token_path=tmp_path / "oauth" / "token.json",
    )
    store = AnalyticsStore(settings.db_path)
    store.save_job(
        AgentState(
            job_id="dash_job_1",
            source_path=sample_mp4,
            source_kind="clip",
            profile="streamers",
            rendered_video_path=sample_mp4,
            rendered_duration_sec=2.0,
            status="dry_run_scheduled",
            seo=SEOPackage(
                title="Dashboard Test #Shorts",
                description="Test desc",
                tags=["Shorts"],
                category_id="20",
                default_language="en",
                scheduled_publish_at_utc="2026-12-04T13:30:00Z",
            ),
        )
    )

    app = create_app(settings=settings, work_dir=Path.cwd(), start_workers=False)
    with TestClient(app) as client:
        r_idx = client.get("/")
        assert r_idx.status_code == 200
        assert "YT Shorts Local Studio" in r_idx.text

        r_status = client.get("/api/status")
        assert r_status.status_code == 200
        s_data = r_status.json()
        assert "services" in s_data and "gpu_vram" in s_data and "stats" in s_data
        assert "ffmpeg" in s_data["services"]

        r_jobs = client.get("/api/jobs")
        assert r_jobs.status_code == 200
        jobs = r_jobs.json()["jobs"]
        assert len(jobs) == 1
        assert jobs[0]["preview_url"] == "/media/rendered/sample_short.mp4"

        r_ana = client.get("/api/analytics")
        assert r_ana.status_code == 200
        assert "guidance" in r_ana.json() and "metrics" in r_ana.json()

        r_prof = client.get("/api/config/profiles")
        assert r_prof.status_code == 200
        assert "streamers" in r_prof.json()["profiles"]
        assert "token_path" not in json.dumps(r_prof.json())

        r_streamers = client.get("/api/config/streamers")
        assert r_streamers.status_code == 200
        assert len(r_streamers.json()["streamers"]) >= 4

        # Autopilot GET + POST persistence
        r_ap_get = client.get("/api/autopilot")
        assert r_ap_get.status_code == 200
        assert r_ap_get.json()["enabled"] is False

        r_ap_post = client.post(
            "/api/autopilot",
            json={
                "enabled": True,
                "daily_times_local": ["09:00", "18:30"],
                "profiles": ["streamers", "kids"],
                "sync_analytics_first": True,
                "dry_run": True,
                "streamer_clip_count": 2,
            },
        )
        assert r_ap_post.status_code == 200
        ap_file = tmp_path / "autopilot_config.json"
        assert ap_file.exists()
        saved_ap = json.loads(ap_file.read_text(encoding="utf-8"))
        assert saved_ap["enabled"] is True
        assert saved_ap["daily_times_local"] == ["09:00", "18:30"]

        # Autopilot deduplicates same date + slot
        slot_utc = datetime(2026, 12, 4, 3, 30, 0, tzinfo=timezone.utc)  # 09:00 +05:30
        tid1 = app.state.autopilot.check_and_trigger(now_utc=slot_utc)
        tid2 = app.state.autopilot.check_and_trigger(now_utc=slot_utc)
        assert tid1 is not None
        assert tid2 is None

        # Tasks & logs endpoints
        r_tasks = client.get("/api/tasks")
        assert r_tasks.status_code == 200
        assert any(t["task_id"] == tid1 for t in r_tasks.json()["tasks"])
        r_logs = client.get(f"/api/tasks/{tid1}/logs")
        assert r_logs.status_code == 200
        assert r_logs.json()["task_id"] == tid1

        # Path-traversal guard (raw and URL-encoded)
        r_trav1 = client.get("/media/rendered/../../.env")
        assert r_trav1.status_code in (400, 404)
        r_trav2 = client.get("/media/rendered/..%2F..%2F.env")
        assert r_trav2.status_code in (400, 404)
        r_trav_del = client.delete("/api/media/rendered/..%2F.env")
        assert r_trav_del.status_code in (400, 404)

        # Valid media stream + delete
        r_mp4 = client.get("/media/rendered/sample_short.mp4")
        assert r_mp4.status_code == 200
        assert len(r_mp4.content) > 0

        r_del = client.delete("/api/media/rendered/sample_short.mp4")
        assert r_del.status_code == 200
        assert not sample_mp4.exists()


def test_render_clipper_sandwich_durations_and_zero_middle_tts_overlap(tmp_path: Path):
    import re

    ff = resolve_ffmpeg_bin()
    # Create a 10.0s source video with a SILENT audio track so any TTS overlap in the middle is detectable
    silent_src = tmp_path / "silent_stream.mp4"
    subprocess.run(
        [
            ff,
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=10.0:size=1280x720:rate=30",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=44100:cl=stereo:d=10.0",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(silent_src),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    intro_wav = tmp_path / "intro.wav"
    outro_wav = tmp_path / "outro.wav"
    _make_wav(intro_wav, duration_sec=2.0)
    _make_wav(outro_wav, duration_sec=3.0)

    editor = ShortsVideoEditor(video_codec="libx264")
    out_mp4 = tmp_path / "sandwich_short.mp4"
    res = editor.render_clipper_sandwich(
        source_video=silent_src,
        output_video=out_mp4,
        start_sec=0.0,
        end_sec=10.0,
        segments=FakeTranscriber().transcribe(silent_src),
        top_headline="EPIC STREAM CLIP",
        intro_wav=intro_wav,
        outro_wav=outro_wav,
        max_duration_sec=58.0,
    )

    assert out_mp4.exists()
    assert probe_video_dimensions(out_mp4) == (1080, 1920)
    assert res.intro_duration_sec == pytest.approx(2.2, abs=0.05)
    assert res.main_duration_sec == pytest.approx(10.0, abs=0.05)
    assert res.outro_duration_sec == pytest.approx(3.3, abs=0.05)
    assert res.total_duration_sec == pytest.approx(15.5, abs=0.35)

    def _max_volume_db(ss: float, dur: float) -> float:
        p = subprocess.run(
            [
                ff,
                "-hide_banner",
                "-ss",
                f"{ss:.2f}",
                "-t",
                f"{dur:.2f}",
                "-i",
                str(out_mp4),
                "-vn",
                "-af",
                "volumedetect",
                "-f",
                "null",
                "-",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )
        m = re.search(r"max_volume:\s*(-?\d+(?:\.\d+)?)\s*dB", p.stderr.decode("utf-8", errors="replace"))
        assert m is not None
        return float(m.group(1))

    # Intro and outro segments carry loud normalized TTS; middle streamer segment stays silent (zero TTS overlap)
    assert _max_volume_db(0.2, 1.5) > -25.0
    assert _max_volume_db(2.6, 9.0) <= -60.0
    assert _max_volume_db(12.5, 2.3) > -25.0


def test_render_clipper_sandwich_zoom_fill_and_loudnorm(tmp_path: Path):
    import re
    from PIL import Image

    ff = resolve_ffmpeg_bin()
    # Create a bright-white 16:9 clip with quiet (-32 dB) 440Hz tone so zoom_fill & loudnorm are measurable
    bright_src = tmp_path / "bright_16x9.mp4"
    subprocess.run(
        [
            ff,
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=white:s=1280x720:r=30:d=5.0",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=5.0,volume=-32dB",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(bright_src),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    intro_wav = tmp_path / "intro.wav"
    outro_wav = tmp_path / "outro.wav"
    _make_wav(intro_wav, duration_sec=2.0)
    _make_wav(outro_wav, duration_sec=3.0)

    editor = ShortsVideoEditor(video_codec="libx264", clip_layout="zoom_fill")
    out_mp4 = tmp_path / "zoom_fill_short.mp4"
    res = editor.render_clipper_sandwich(
        source_video=bright_src,
        output_video=out_mp4,
        start_sec=0.0,
        end_sec=5.0,
        segments=[],
        top_headline="Clean Title",
        intro_wav=intro_wav,
        outro_wav=outro_wav,
        max_duration_sec=58.0,
    )
    assert out_mp4.exists()
    assert probe_video_dimensions(out_mp4) == (1080, 1920)
    assert res.main_duration_sec == pytest.approx(5.0, abs=0.05)

    # Verify zoom_fill foreground fills >= 68% of the 1080x1920 frame (compared to ~31% for blur_fit)
    frame_png = tmp_path / "mid_frame.png"
    subprocess.run(
        [
            ff,
            "-y",
            "-ss",
            "4.0",
            "-i",
            str(out_mp4),
            "-frames:v",
            "1",
            str(frame_png),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    img = Image.open(frame_png).convert("L")
    bright_pixels = sum(1 for px in img.getdata() if px > 225)
    fill_ratio = bright_pixels / float(1080 * 1920)
    assert fill_ratio >= 0.65

    # Verify quiet -32 dB source audio in middle segment was normalized toward -14 LUFS
    vol_proc = subprocess.run(
        [
            ff,
            "-hide_banner",
            "-ss",
            "2.8",
            "-t",
            "4.0",
            "-i",
            str(out_mp4),
            "-vn",
            "-af",
            "volumedetect",
            "-f",
            "null",
            "-",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    m = re.search(
        r"mean_volume:\s*(-?\d+(?:\.\d+)?)\s*dB",
        vol_proc.stderr.decode("utf-8", errors="replace"),
    )
    assert m is not None
    assert float(m.group(1)) > -20.0


def test_fresh_upload_ranking_prefers_under_12h_and_skips_processed(tmp_path: Path):
    cfg_path = tmp_path / "streamers.json"
    cfg_path.write_text(
        json.dumps(
            {
                "preferred_fresh_hours": 12,
                "max_age_hours": 72,
                "playlist_scan_limit": 6,
                "streamers": [
                    {
                        "name": "IShowSpeed",
                        "channel_urls": ["https://www.youtube.com/@IShowSpeed/streams"],
                    },
                    {
                        "name": "N3on",
                        "channel_urls": ["https://www.youtube.com/@N3on/streams"],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    settings = Settings(db_path=tmp_path / "state.db", streamers_path=cfg_path)
    store = AnalyticsStore(settings.db_path)
    # Processed 2h-old video must be skipped
    store.mark_source_processed("https://www.youtube.com/watch?v=seen2h", "IShowSpeed")
    fetcher = StreamerClipFetcher(settings=settings, store=store)

    now = datetime(2026, 12, 7, 12, 0, 0, tzinfo=timezone.utc)
    ts_2h = int(now.timestamp() - 2 * 3600)
    ts_4h = int(now.timestamp() - 4 * 3600)
    ts_36h = int(now.timestamp() - 36 * 3600)
    ts_90h = int(now.timestamp() - 90 * 3600)

    class FakeProc:
        def __init__(self, lines):
            self.returncode = 0
            self.stdout = ("\n".join(lines)).encode("utf-8")
            self.stderr = b""

    def fake_runner(cmd, **_kw):
        url = cmd[-1]
        if "IShowSpeed" in url:
            return FakeProc(
                [
                    json.dumps({"id": "seen2h", "title": "Already Clipped", "duration": 300, "timestamp": ts_2h}),
                    json.dumps({"id": "speed36h", "title": "36h Old Stream", "duration": 600, "timestamp": ts_36h}),
                    json.dumps({"id": "speed90h", "title": "Too Old Stream", "duration": 600, "timestamp": ts_90h}),
                ]
            )
        if "N3on" in url:
            return FakeProc(
                [
                    json.dumps({"id": "neon4h", "title": "4h Fresh Stream", "duration": 400, "timestamp": ts_4h}),
                ]
            )
        return FakeProc([])

    cands = fetcher.discover_candidates(runner=fake_runner, now_utc=now)
    ids = [c.video_id for c in cands]
    assert "seen2h" not in ids
    assert "speed90h" not in ids
    assert ids == ["neon4h", "speed36h"]
    assert cands[0].upload_age_hours == pytest.approx(4.0, abs=0.05)
    assert cands[1].upload_age_hours == pytest.approx(36.0, abs=0.05)


def test_tight_18_32s_pacing_clamping_and_leading_silence_trim(tmp_path: Path):
    # Clamp rules: target 14-24s, hard clamp [12s, 25s]
    s_long, e_long = clamp_hype_segment(5.0, 50.0, total_duration=90.0, anchor_sec=28.0)
    assert 12.0 <= (e_long - s_long) <= 25.0

    s_short, e_short = clamp_hype_segment(10.0, 14.0, total_duration=90.0, anchor_sec=12.0)
    assert 12.0 <= (e_short - s_short) <= 25.0

    # Generate 24s video with 1.0s leading silence followed by 23s of 440Hz tone
    ff = resolve_ffmpeg_bin()
    src_with_silence = tmp_path / "leading_silence_24s.mp4"
    subprocess.run(
        [
            ff,
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=24.0:size=1280x720:rate=30",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=44100:cl=stereo:d=1.0",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=23.0",
            "-filter_complex",
            "[1:a][2:a]concat=n=2:v=0:a=1[aout]",
            "-map",
            "0:v",
            "-map",
            "[aout]",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(src_with_silence),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    settings = Settings(
        output_dir=tmp_path / "out",
        quarantine_dir=tmp_path / "quarantine",
        db_path=tmp_path / "state.db",
        streamers_path=Path("streamers.json"),
        video_codec="libx264",
    )
    store = AnalyticsStore(settings.db_path)
    fetcher = StreamerClipFetcher(settings=settings, store=store)

    class OverlongSegmentLLM(FakeLLM):
        def chat_json(self, system_prompt: str, user_prompt: str, temperature=None):
            res = super().chat_json(system_prompt, user_prompt, temperature=temperature)
            if "reaction clipper" in system_prompt.lower():
                res["start_sec"] = 0.0
                res["end_sec"] = 24.0
            return res

    class FastSandwichTTS:
        def synthesize(self, text: str, output_wav: Path):
            dur = 2.4 if "outro" not in output_wav.stem else 3.3
            return _make_wav(output_wav, duration_sec=dur)

    cand, plan = fetcher.plan_streamer_clip(
        media_path=src_with_silence,
        creator_name="IShowSpeed",
        attribution="Original stream moment by IShowSpeed",
        transcript=[TranscriptSegment(start=1.1, end=22.0, text="Bro what just happened right now!")],
        total_duration=24.0,
        llm=OverlongSegmentLLM(),  # type: ignore[arg-type]
        tts=FastSandwichTTS(),  # type: ignore[arg-type]
        job_id="pace_test",
    )

    # Leading 1.0s silence should have been trimmed (~0.92s offset)
    assert cand.start_sec >= 0.6
    assert 12.0 <= (cand.end_sec - cand.start_sec) <= 25.0

    editor = ShortsVideoEditor(video_codec="libx264")
    out_mp4 = tmp_path / "out" / "paced_short.mp4"
    res = editor.render_clipper_sandwich(
        source_video=src_with_silence,
        output_video=out_mp4,
        start_sec=cand.start_sec,
        end_sec=cand.end_sec,
        segments=[TranscriptSegment(start=1.1, end=22.0, text="Bro what just happened right now!")],
        top_headline=plan.intro_hook_text,
        intro_wav=plan.intro_audio_path,
        outro_wav=plan.outro_audio_path,
        max_duration_sec=32.0,
    )
    assert 18.0 <= res.total_duration_sec <= 32.0
    assert 12.0 <= res.main_duration_sec <= 25.0


def test_debate_outro_open_loop_headline_and_streamer_seo_title(tmp_path: Path):
    # Outro MUST end with '?' and reject banned phrases ("Subscribe", "Follow for more", "Here is why")
    fb_outro = "Chat actually lost it. Was that fair or way too far?"
    assert sanitize_clipper_line(
        "Subscribe for more clips right now.",
        min_words=8,
        max_words=12,
        fallback=fb_outro,
        require_question=True,
    ).endswith("?")
    assert sanitize_clipper_line(
        "Here is why this moment matters so much to everyone.",
        min_words=8,
        max_words=12,
        fallback=fb_outro,
        require_question=True,
    ) == fb_outro
    no_q = sanitize_clipper_line(
        "Bro literally lost his mind on stream in front of chat.",
        min_words=8,
        max_words=12,
        fallback=fb_outro,
        require_question=True,
    )
    assert no_q.endswith("?")

    headline = format_top_headline("IShowSpeed Instantly Regretted Doing That Backflip", max_chars=30, max_words=6)
    assert len(headline) <= 30
    assert len(headline.split()) <= 6

    # Streamer SEO title: starts with streamer name, ends with #Shorts, <= 55 chars
    formatted = format_streamer_shorts_title(
        "Instantly Regretted Doing This Wild Backflip On Live Stream # Shorts",
        streamer_name="IShowSpeed",
        max_total_chars=55,
    )
    assert formatted.startswith("IShowSpeed ")
    assert formatted.endswith(" #Shorts")
    assert "# Shorts" not in formatted
    assert len(formatted) <= 55

    class LongTitleLLM:
        def chat_json(self, *_args, **_kwargs):
            return {
                "title": "Why This Live Stream Moment Broke The Entire Internet Today #Shorts",
                "description": "Wild reaction clip.",
                "tags": ["IShowSpeed", "Shorts"],
            }

    settings = Settings(db_path=tmp_path / "state.db")
    settings.apply_profile("streamers")
    packager = SEOPackager(settings=settings, llm=LongTitleLLM())  # type: ignore[arg-type]
    st = AgentState(
        job_id="seo_stream_1",
        source_path=tmp_path / "stream.mp4",
        source_kind="clip",
        source_attribution="Original stream moment by IShowSpeed — transformative commentary",
        creator_name="IShowSpeed",
        profile="streamers",
        episode_genre="streamer_clip",
    )
    seo = packager.build_package(st, analytics_hint="", already_scheduled_utc=[])
    assert seo.title.startswith("IShowSpeed ")
    assert seo.title.endswith(" #Shorts")
    assert len(seo.title) <= 55


def test_commercial_safe_mode_image_config_and_guardrails(monkeypatch, tmp_path: Path, capsys):
    for var in (
        "COMMERCIAL_SAFE_MODE",
        "IMAGE_MODEL_ID",
        "SDXL_MODEL_ID",
        "IMAGE_STEPS",
        "SDXL_STEPS",
        "IMAGE_GUIDANCE_SCALE",
        "SDXL_GUIDANCE_SCALE",
        "IMAGE_WIDTH",
        "SDXL_WIDTH",
        "IMAGE_HEIGHT",
        "SDXL_HEIGHT",
        "CONFIG_PATH",
    ):
        monkeypatch.delenv(var, raising=False)

    empty_env = tmp_path / "empty.env"
    empty_env.write_text("", encoding="utf-8")

    # 1. Commercial-safe default uses Apache-2.0 segmind/SSD-1B with CFG 7.5 and 25 steps
    cfg_default = Settings.from_env(
        env_file=empty_env,
        config_file=Path("config.example.json"),
    )
    assert cfg_default.commercial_safe_mode is True
    assert cfg_default.sdxl_model_id == "segmind/SSD-1B"
    assert cfg_default.sdxl_steps == 25
    assert cfg_default.sdxl_guidance_scale == pytest.approx(7.5)
    assert cfg_default.sdxl_width == 576
    assert cfg_default.sdxl_height == 1024

    # 2. Explicit non-commercial model is blocked when COMMERCIAL_SAFE_MODE=true
    blocked_settings = Settings(
        commercial_safe_mode=True,
        sdxl_model_id="stabilityai/sdxl-turbo",
        sdxl_steps=4,
        sdxl_guidance_scale=0.0,
    )
    with pytest.raises(ValueError, match="COMMERCIAL_SAFE_MODE=true"):
        SceneImageGenerator(blocked_settings).validate_model_license()

    # 3. COMMERCIAL_SAFE_MODE=false selects sdxl-turbo (4 steps, cfg=0.0) and emits notice
    monkeypatch.setenv("COMMERCIAL_SAFE_MODE", "false")
    nc_settings = Settings.from_env(
        env_file=empty_env,
        config_file=tmp_path / "missing_config.json",
    )
    assert nc_settings.commercial_safe_mode is False
    assert nc_settings.sdxl_model_id == "stabilityai/sdxl-turbo"
    assert nc_settings.sdxl_steps == 4
    assert nc_settings.sdxl_guidance_scale == pytest.approx(0.0)

    SceneImageGenerator(nc_settings).validate_model_license()
    captured = capsys.readouterr()
    assert "non-commercial" in captured.out.lower()


def test_build_commercial_bundle_excludes_secrets_and_aborts_on_leak(tmp_path: Path):
    import zipfile
    from scripts import build_commercial_bundle as packager

    repo = tmp_path / "repo"
    (repo / "yt_agent").mkdir(parents=True)
    (repo / "yt_agent" / "__init__.py").write_text('__version__ = "1.0.0"\n', encoding="utf-8")
    (repo / "main.py").write_text("print('ok')\n", encoding="utf-8")
    (repo / "requirements.txt").write_text("requests>=2.32.0\n", encoding="utf-8")
    (repo / "pyproject.toml").write_text('[project]\nname = "yt-shorts-agent"\n', encoding="utf-8")
    (repo / ".env.example").write_text("LLM_API_KEY=local-no-key-required\n", encoding="utf-8")
    (repo / "config.example.json").write_text('{"commercial_safe_mode": true}\n', encoding="utf-8")
    (repo / "THIRD_PARTY_NOTICES.md").write_text("# Third-Party Notices\n", encoding="utf-8")
    (repo / "SETUP_GUIDE.md").write_text("# Setup Guide\n", encoding="utf-8")
    (repo / "LICENSE").write_text("# PolyForm Noncommercial License 1.0.0\n", encoding="utf-8")
    (repo / "LICENSE-COMMERCIAL.md").write_text(
        "# Commercial License Agreement\nSingle-creator commercial terms.\n",
        encoding="utf-8",
    )

    # Plant forbidden secrets, DBs, caches, and model weights that MUST be excluded
    (repo / ".git").mkdir()
    (repo / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (repo / "secrets").mkdir()
    (repo / "secrets" / "token_streamers.json").write_text(
        json.dumps({"refresh" + "_token": "unit_test_placeholder_value"}) + "\n",
        encoding="utf-8",
    )
    (repo / ".env").write_text("SECRET=1\n", encoding="utf-8")
    (repo / "client_secret_123.json").write_text(
        json.dumps({"installed": {"client" + "_id": "abc"}}) + "\n",
        encoding="utf-8",
    )
    (repo / "token_kids.json").write_text('{"token": "xyz"}\n', encoding="utf-8")
    (repo / "data").mkdir()
    (repo / "data" / "agent_state.db").write_bytes(b"sqlite")
    (repo / "local.sqlite3").write_bytes(b"sqlite")
    (repo / "models").mkdir()
    (repo / "models" / "voice.onnx").write_bytes(b"weights")
    (repo / "cached.safetensors").write_bytes(b"weights")
    (repo / "__pycache__").mkdir()
    (repo / "__pycache__" / "main.cpython-313.pyc").write_bytes(b"pyc")
    (repo / ".venv").mkdir()
    (repo / ".venv" / "pyvenv.cfg").write_text("home = C:\\Python\n", encoding="utf-8")
    (repo / "outputs").mkdir()
    (repo / "outputs" / "demo.mp4").write_bytes(b"mp4")

    out_zip = tmp_path / "dist" / "bundle.zip"
    rc = packager.main(["--root", str(repo), "--output", str(out_zip)])
    assert rc == 0
    assert out_zip.exists()

    with zipfile.ZipFile(out_zip, "r") as zf:
        names = set(zf.namelist())
        assert "LICENSE.md" in names
        assert "LICENSE" not in names
        assert "LICENSE-COMMERCIAL.md" not in names
        assert "Commercial License Agreement" in zf.read("LICENSE.md").decode("utf-8")
        assert "THIRD_PARTY_NOTICES.md" in names
        assert "SETUP_GUIDE.md" in names
        assert ".env.example" in names
        assert "config.example.json" in names
        for forbidden in (
            ".git/HEAD",
            "secrets/token_streamers.json",
            ".env",
            "client_secret_123.json",
            "token_kids.json",
            "data/agent_state.db",
            "local.sqlite3",
            "models/voice.onnx",
            "cached.safetensors",
            "__pycache__/main.cpython-313.pyc",
            ".venv/pyvenv.cfg",
            "outputs/demo.mp4",
        ):
            assert forbidden not in names

    # Inject a leaked secret into a copy and verify the safety gate aborts
    leaked_zip = tmp_path / "leaked.zip"
    fake_secret = "GOCSPX-" + "UnitTestFakeSecretValue1234"
    with zipfile.ZipFile(out_zip, "r") as zin, zipfile.ZipFile(leaked_zip, "w") as zout:
        for item in zin.infolist():
            zout.writestr(item, zin.read(item.filename))
        zout.writestr("yt_agent/leaked_cfg.txt", f"oauth={fake_secret}\n")

    with pytest.raises(ValueError, match="safety check failed"):
        packager.verify_commercial_archive(leaked_zip)







