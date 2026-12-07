"""Shared typed state objects passed across agentic pipeline nodes."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

SourceKind = Literal["own", "clip", "kids_ai", "comedy_ai"]
EpisodeGenre = Literal["story", "fun_fact", "comedy"]


@dataclass
class WordStamp:
    word: str
    start: float
    end: float


@dataclass
class TranscriptSegment:
    start: float
    end: float
    text: str
    words: List[WordStamp] = field(default_factory=list)


@dataclass
class ClipCandidate:
    start_sec: float
    end_sec: float
    hook_title: str
    reason: str
    estimated_retention_score: int  # 0-100


@dataclass
class TransformPlan:
    intro_hook_text: str
    commentary_script: str
    outro_takeaway: str
    source_attribution: str
    contains_synthetic_media: bool = False
    commentary_audio_path: Optional[Path] = None
    commentary_duration_sec: float = 0.0
    intro_hook_speech: str = ""
    outro_commentary_speech: str = ""
    intro_audio_path: Optional[Path] = None
    intro_duration_sec: float = 0.0
    outro_audio_path: Optional[Path] = None
    outro_duration_sec: float = 0.0
    main_clip_duration_sec: float = 0.0


@dataclass
class ComplianceReport:
    passed: bool
    score: int  # 0-100
    transformative_ratio: float
    max_history_similarity: float
    contains_synthetic_media: bool
    reasons: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


@dataclass
class SEOPackage:
    title: str
    description: str
    tags: List[str]
    category_id: str
    default_language: str
    scheduled_publish_at_utc: Optional[str] = None


@dataclass
class TrendTopic:
    topic: str
    genre: EpisodeGenre
    pillar: str
    takeaway: str
    source: str = "bible"


@dataclass
class KidsScene:
    scene_id: int
    narration: str
    visual_prompt: str
    camera_motion: Literal["zoom_in", "zoom_out", "pan_left", "pan_right"] = "zoom_in"
    image_path: Optional[Path] = None
    audio_path: Optional[Path] = None
    duration_sec: float = 0.0


@dataclass
class KidsEpisodePlan:
    topic: str
    genre: EpisodeGenre
    title_idea: str
    learning_takeaway: str
    intro_hook_text: str
    scenes: List[KidsScene] = field(default_factory=list)
    seed: int = 42


@dataclass
class AgentState:
    job_id: str
    source_path: Path
    source_kind: SourceKind
    source_attribution: str = ""
    creator_name: str = ""
    source_age_hours: Optional[float] = None
    profile: str = "default"
    episode_genre: str = ""
    made_for_kids: bool = False
    transcript: List[TranscriptSegment] = field(default_factory=list)
    selected_clip: Optional[ClipCandidate] = None
    transform_plan: Optional[TransformPlan] = None
    kids_plan: Optional[KidsEpisodePlan] = None
    rendered_video_path: Optional[Path] = None
    rendered_duration_sec: float = 0.0
    compliance: Optional[ComplianceReport] = None
    seo: Optional[SEOPackage] = None
    youtube_video_id: Optional[str] = None
    status: str = "initialized"
    error: Optional[str] = None
    audit_log: List[Dict[str, Any]] = field(default_factory=list)

    def log(self, stage: str, detail: str, **extra: Any) -> None:
        entry = {"stage": stage, "detail": detail, **extra}
        self.audit_log.append(entry)
