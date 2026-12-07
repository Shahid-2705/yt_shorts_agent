"""Typed configuration loader for the local YouTube Shorts agent."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    def load_dotenv(*_args, **_kwargs) -> bool:
        return False


def _as_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class Settings:
    # Local LLM (Ollama / llama.cpp OpenAI-compatible server)
    llm_base_url: str = "http://localhost:11434/v1"
    llm_api_key: str = "local-no-key-required"
    llm_model: str = "qwen2.5:7b-instruct"
    llm_temperature: float = 0.4
    llm_timeout_sec: int = 120

    # faster-whisper
    whisper_model: str = "medium"
    whisper_device: str = "cuda"
    whisper_compute_type: str = "int8_float16"

    # Video encoder, layout & binary overrides
    video_codec: str = "auto"  # auto | libx264 | h264_nvenc
    clip_layout: str = "zoom_fill"  # zoom_fill | blur_fit | split_cam
    ffmpeg_bin: str = ""
    ffprobe_bin: str = ""

    # Primary TTS (edge-tts) + local fallbacks (piper -> pyttsx3)
    tts_backend: str = "edge"  # edge | piper | pyttsx3 | none
    edge_tts_voice: str = "en-US-AndrewMultilingualNeural"
    edge_tts_rate: str = "+8%"
    piper_bin: str = "piper"
    piper_model_path: str = "./models/en_US-lessac-medium.onnx"

    # Paths
    own_input_dir: Path = Path("./inbox/own")
    clip_input_dir: Path = Path("./inbox/clips")
    streamers_input_dir: Path = Path("./inbox/streamers")
    output_dir: Path = Path("./rendered_shorts")
    quarantine_dir: Path = Path("./quarantine")
    db_path: Path = Path("./data/agent_state.db")
    character_bible_path: Path = Path("./character_bible.json")
    comedy_bible_path: Path = Path("./comedy_bible.json")
    profiles_path: Path = Path("./profiles.json")
    streamers_path: Path = Path("./streamers.json")
    bgm_dir: Path = Path("./assets/bgm")
    active_profile: str = "default"
    default_made_for_kids: bool = False

    # Autonomous Kids AI Shorts (SDXL-Turbo + Trend Cache)
    sdxl_model_id: str = "stabilityai/sdxl-turbo"
    sdxl_steps: int = 4
    sdxl_width: int = 576
    sdxl_height: int = 1024
    trend_cache_ttl_hours: int = 24
    max_daily_trend_searches: int = 10

    # Monetization & Compliance Guardrails
    max_short_duration_sec: float = 58.0
    min_clip_commentary_ratio: float = 0.18
    max_title_similarity: float = 0.72
    min_compliance_score: int = 75
    default_contains_synthetic_media: bool = False

    # YouTube Data API v3 & Scheduling
    youtube_client_secrets: Path = Path("./secrets/client_secrets.json")
    youtube_token_path: Path = Path("./secrets/token.json")
    youtube_category_id: str = "28"  # Science & Technology
    youtube_default_language: str = "en"
    schedule_timezone_offset: str = "+05:30"
    schedule_slots_local: List[str] = field(default_factory=lambda: ["11:00", "17:30", "21:00"])
    max_daily_api_uploads: int = 6

    @classmethod
    def from_env(
        cls,
        env_file: str | Path | None = None,
        profile: str = "default",
    ) -> "Settings":
        if env_file:
            load_dotenv(env_file)
        else:
            load_dotenv()

        slots_raw = os.getenv("SCHEDULE_SLOTS_LOCAL", "11:00,17:30,21:00")
        slots = [s.strip() for s in slots_raw.split(",") if s.strip()]

        settings = cls(
            llm_base_url=os.getenv("LLM_BASE_URL", cls.llm_base_url),
            llm_api_key=os.getenv("LLM_API_KEY", cls.llm_api_key),
            llm_model=os.getenv("LLM_MODEL", cls.llm_model),
            llm_temperature=float(os.getenv("LLM_TEMPERATURE", str(cls.llm_temperature))),
            llm_timeout_sec=int(os.getenv("LLM_TIMEOUT_SEC", str(cls.llm_timeout_sec))),
            whisper_model=os.getenv("WHISPER_MODEL", cls.whisper_model),
            whisper_device=os.getenv("WHISPER_DEVICE", cls.whisper_device),
            whisper_compute_type=os.getenv("WHISPER_COMPUTE_TYPE", cls.whisper_compute_type),
            video_codec=os.getenv("VIDEO_CODEC", cls.video_codec).lower(),
            clip_layout=os.getenv("CLIP_LAYOUT", cls.clip_layout).strip().lower(),
            ffmpeg_bin=os.getenv("FFMPEG_BIN", cls.ffmpeg_bin),
            ffprobe_bin=os.getenv("FFPROBE_BIN", cls.ffprobe_bin),
            tts_backend=os.getenv("TTS_BACKEND", cls.tts_backend).strip().lower(),
            edge_tts_voice=os.getenv("EDGE_TTS_VOICE", cls.edge_tts_voice).strip(),
            edge_tts_rate=os.getenv("EDGE_TTS_RATE", cls.edge_tts_rate).strip(),
            piper_bin=os.getenv("PIPER_BIN", cls.piper_bin),
            piper_model_path=os.getenv("PIPER_MODEL_PATH", cls.piper_model_path),
            own_input_dir=Path(os.getenv("OWN_INPUT_DIR", "./inbox/own")),
            clip_input_dir=Path(os.getenv("CLIP_INPUT_DIR", "./inbox/clips")),
            streamers_input_dir=Path(os.getenv("STREAMERS_INPUT_DIR", "./inbox/streamers")),
            output_dir=Path(os.getenv("OUTPUT_DIR", "./rendered_shorts")),
            quarantine_dir=Path(os.getenv("QUARANTINE_DIR", "./quarantine")),
            db_path=Path(os.getenv("DB_PATH", "./data/agent_state.db")),
            character_bible_path=Path(os.getenv("CHARACTER_BIBLE_PATH", "./character_bible.json")),
            comedy_bible_path=Path(os.getenv("COMEDY_BIBLE_PATH", "./comedy_bible.json")),
            profiles_path=Path(os.getenv("PROFILES_PATH", "./profiles.json")),
            streamers_path=Path(os.getenv("STREAMERS_PATH", "./streamers.json")),
            bgm_dir=Path(os.getenv("BGM_DIR", "./assets/bgm")),
            sdxl_model_id=os.getenv("SDXL_MODEL_ID", cls.sdxl_model_id),
            sdxl_steps=int(os.getenv("SDXL_STEPS", str(cls.sdxl_steps))),
            sdxl_width=int(os.getenv("SDXL_WIDTH", str(cls.sdxl_width))),
            sdxl_height=int(os.getenv("SDXL_HEIGHT", str(cls.sdxl_height))),
            trend_cache_ttl_hours=int(os.getenv("TREND_CACHE_TTL_HOURS", str(cls.trend_cache_ttl_hours))),
            max_daily_trend_searches=int(
                os.getenv("MAX_DAILY_TREND_SEARCHES", str(cls.max_daily_trend_searches))
            ),
            max_short_duration_sec=float(os.getenv("MAX_SHORT_DURATION_SEC", "58.0")),
            min_clip_commentary_ratio=float(os.getenv("MIN_CLIP_COMMENTARY_RATIO", "0.18")),
            max_title_similarity=float(os.getenv("MAX_TITLE_SIMILARITY", "0.72")),
            min_compliance_score=int(os.getenv("MIN_COMPLIANCE_SCORE", "75")),
            default_contains_synthetic_media=_as_bool(
                os.getenv("DEFAULT_CONTAINS_SYNTHETIC_MEDIA"), False
            ),
            youtube_client_secrets=Path(
                os.getenv("YOUTUBE_CLIENT_SECRETS", "./secrets/client_secrets.json")
            ),
            youtube_token_path=Path(os.getenv("YOUTUBE_TOKEN_PATH", "./secrets/token.json")),
            youtube_category_id=os.getenv("YOUTUBE_CATEGORY_ID", "28"),
            youtube_default_language=os.getenv("YOUTUBE_DEFAULT_LANGUAGE", "en"),
            schedule_timezone_offset=os.getenv("SCHEDULE_TIMEZONE_OFFSET", "+05:30"),
            schedule_slots_local=slots or ["11:00", "17:30", "21:00"],
            max_daily_api_uploads=int(os.getenv("MAX_DAILY_API_UPLOADS", "6")),
        )
        if profile and profile != "default":
            settings.apply_profile(profile)
        return settings

    def apply_profile(self, profile_name: str) -> None:
        """Applies channel-specific OAuth token, made_for_kids, category, and slots from profiles.json."""
        import json

        if not self.profiles_path.exists():
            raise FileNotFoundError(f"Profile registry not found: {self.profiles_path}")
        raw = json.loads(self.profiles_path.read_text(encoding="utf-8"))
        profiles = raw.get("profiles", {})
        if profile_name not in profiles:
            raise ValueError(
                f"Unknown profile '{profile_name}'. Available: {', '.join(sorted(profiles))}"
            )
        cfg = profiles[profile_name]
        self.active_profile = profile_name
        if cfg.get("token_path"):
            self.youtube_token_path = Path(cfg["token_path"])
        if "made_for_kids" in cfg:
            self.default_made_for_kids = bool(cfg["made_for_kids"])
        if cfg.get("category_id"):
            self.youtube_category_id = str(cfg["category_id"])
        if cfg.get("schedule_slots_local"):
            self.schedule_slots_local = [str(s) for s in cfg["schedule_slots_local"]]

    def ensure_dirs(self) -> None:
        for path in (
            self.own_input_dir,
            self.clip_input_dir,
            self.streamers_input_dir,
            self.output_dir,
            self.quarantine_dir,
            self.db_path.parent,
            self.youtube_token_path.parent,
        ):
            path.mkdir(parents=True, exist_ok=True)
