"""Typed configuration loader for the local YouTube Shorts agent."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    def load_dotenv(*_args, **_kwargs) -> bool:
        return False


COMMERCIAL_DEFAULT_IMAGE_MODEL_ID = "segmind/SSD-1B"
COMMERCIAL_DEFAULT_IMAGE_STEPS = 25
COMMERCIAL_DEFAULT_IMAGE_GUIDANCE_SCALE = 7.5

NON_COMMERCIAL_PREVIEW_IMAGE_MODEL_ID = "stabilityai/sdxl-turbo"
NON_COMMERCIAL_PREVIEW_IMAGE_STEPS = 4
NON_COMMERCIAL_PREVIEW_IMAGE_GUIDANCE_SCALE = 0.0

NON_COMMERCIAL_IMAGE_MODEL_PREFIXES = (
    "stabilityai/sdxl-turbo",
    "stabilityai/sd-turbo",
    "stabilityai/stable-diffusion-3",
)


def is_non_commercial_image_model(model_id: str) -> bool:
    """Returns True if model_id is a known non-commercial research-licensed diffusion model."""
    norm = (model_id or "").strip().lower()
    if not norm:
        return False
    if any(norm.startswith(prefix) for prefix in NON_COMMERCIAL_IMAGE_MODEL_PREFIXES):
        return True
    return norm in ("sdxl-turbo", "sd-turbo") or norm.endswith(("/sdxl-turbo", "/sd-turbo"))


def default_image_params_for_model(model_id: str) -> Tuple[int, float]:
    """Returns sensible (num_inference_steps, guidance_scale) defaults for a diffusers model."""
    norm = (model_id or "").strip().lower()
    if is_non_commercial_image_model(norm) or norm.endswith("-turbo"):
        return (
            NON_COMMERCIAL_PREVIEW_IMAGE_STEPS,
            NON_COMMERCIAL_PREVIEW_IMAGE_GUIDANCE_SCALE,
        )
    return (
        COMMERCIAL_DEFAULT_IMAGE_STEPS,
        COMMERCIAL_DEFAULT_IMAGE_GUIDANCE_SCALE,
    )


def _as_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _load_json_config(config_path: Optional[Path]) -> Dict[str, Any]:
    if not config_path or not config_path.exists():
        return {}
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    return raw if isinstance(raw, dict) else {}


def _cfg_get(cfg: Dict[str, Any], section: str, key: str, default: Any = None) -> Any:
    sec = cfg.get(section)
    if isinstance(sec, dict) and key in sec:
        return sec[key]
    return cfg.get(key, default)


def _env_first(*names: str) -> Optional[str]:
    for name in names:
        val = os.getenv(name)
        if val is not None and val.strip() != "":
            return val
    return None


@dataclass
class Settings:
    # Hardware optimization profile: auto | cpu | igpu | dgpu
    hardware_profile: str = "auto"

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
    video_codec: str = "auto"  # auto | libx264 | h264_nvenc | h264_qsv | h264_amf | h264_mf | h264_videotoolbox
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

    # Autonomous Kids & Comedy AI Shorts (Commercial-safe diffusers backend + Trend Cache)
    commercial_safe_mode: bool = True
    sdxl_model_id: str = COMMERCIAL_DEFAULT_IMAGE_MODEL_ID
    sdxl_steps: int = COMMERCIAL_DEFAULT_IMAGE_STEPS
    sdxl_guidance_scale: float = COMMERCIAL_DEFAULT_IMAGE_GUIDANCE_SCALE
    sdxl_width: int = 576
    sdxl_height: int = 1024
    trend_cache_ttl_hours: int = 24
    max_daily_trend_searches: int = 10

    @property
    def image_model_id(self) -> str:
        return self.sdxl_model_id

    @property
    def image_steps(self) -> int:
        return self.sdxl_steps

    @property
    def image_guidance_scale(self) -> float:
        return self.sdxl_guidance_scale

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
        config_file: str | Path | None = None,
    ) -> "Settings":
        try:
            if env_file:
                load_dotenv(env_file)
            else:
                load_dotenv()
        except PermissionError:
            pass

        cfg_candidate = (
            Path(config_file)
            if config_file
            else Path(os.getenv("CONFIG_PATH", "./config.json"))
        )
        cfg = _load_json_config(cfg_candidate)

        commercial_safe_mode = _as_bool(
            _env_first("COMMERCIAL_SAFE_MODE"),
            _as_bool(cfg.get("commercial_safe_mode"), cls.commercial_safe_mode),
        )

        configured_model = _env_first("IMAGE_MODEL_ID", "SDXL_MODEL_ID") or str(
            _cfg_get(cfg, "image_backend", "model_id", "") or ""
        ).strip()
        if configured_model:
            resolved_model_id = configured_model.strip()
        elif commercial_safe_mode:
            resolved_model_id = COMMERCIAL_DEFAULT_IMAGE_MODEL_ID
        else:
            resolved_model_id = NON_COMMERCIAL_PREVIEW_IMAGE_MODEL_ID

        default_steps, default_guidance = default_image_params_for_model(resolved_model_id)
        raw_steps = _env_first("IMAGE_STEPS", "SDXL_STEPS")
        if raw_steps is not None:
            resolved_steps = int(raw_steps)
        else:
            resolved_steps = int(_cfg_get(cfg, "image_backend", "steps", default_steps))

        raw_guidance = _env_first("IMAGE_GUIDANCE_SCALE", "SDXL_GUIDANCE_SCALE")
        if raw_guidance is not None:
            resolved_guidance = float(raw_guidance)
        else:
            resolved_guidance = float(
                _cfg_get(cfg, "image_backend", "guidance_scale", default_guidance)
            )

        raw_width = _env_first("IMAGE_WIDTH", "SDXL_WIDTH")
        resolved_width = (
            int(raw_width)
            if raw_width is not None
            else int(_cfg_get(cfg, "image_backend", "width", cls.sdxl_width))
        )
        raw_height = _env_first("IMAGE_HEIGHT", "SDXL_HEIGHT")
        resolved_height = (
            int(raw_height)
            if raw_height is not None
            else int(_cfg_get(cfg, "image_backend", "height", cls.sdxl_height))
        )

        slots_cfg = _cfg_get(cfg, "youtube", "schedule_slots_local", None)
        slots_raw = os.getenv("SCHEDULE_SLOTS_LOCAL")
        if slots_raw is not None:
            slots = [s.strip() for s in slots_raw.split(",") if s.strip()]
        elif isinstance(slots_cfg, list) and slots_cfg:
            slots = [str(s).strip() for s in slots_cfg if str(s).strip()]
        else:
            slots = ["11:00", "17:30", "21:00"]

        from .hardware import VALID_HARDWARE_OVERRIDES, load_saved_hardware_override

        db_path_resolved = Path(
            os.getenv("DB_PATH", str(_cfg_get(cfg, "paths", "db_path", "./data/agent_state.db")))
        )
        raw_hw = (
            os.getenv("HARDWARE_PROFILE")
            or str(_cfg_get(cfg, "hardware", "profile", "") or "")
        ).strip().lower()
        if raw_hw not in VALID_HARDWARE_OVERRIDES:
            raw_hw = load_saved_hardware_override(db_path_resolved.parent / "hardware_profile.json")

        settings = cls(
            hardware_profile=raw_hw,
            llm_base_url=os.getenv(
                "LLM_BASE_URL", str(_cfg_get(cfg, "llm", "base_url", cls.llm_base_url))
            ),
            llm_api_key=os.getenv(
                "LLM_API_KEY", str(_cfg_get(cfg, "llm", "api_key", cls.llm_api_key))
            ),
            llm_model=os.getenv(
                "LLM_MODEL", str(_cfg_get(cfg, "llm", "model", cls.llm_model))
            ),
            llm_temperature=float(
                os.getenv(
                    "LLM_TEMPERATURE",
                    str(_cfg_get(cfg, "llm", "temperature", cls.llm_temperature)),
                )
            ),
            llm_timeout_sec=int(
                os.getenv(
                    "LLM_TIMEOUT_SEC",
                    str(_cfg_get(cfg, "llm", "timeout_sec", cls.llm_timeout_sec)),
                )
            ),
            whisper_model=os.getenv(
                "WHISPER_MODEL", str(_cfg_get(cfg, "whisper", "model", cls.whisper_model))
            ),
            whisper_device=os.getenv(
                "WHISPER_DEVICE", str(_cfg_get(cfg, "whisper", "device", cls.whisper_device))
            ),
            whisper_compute_type=os.getenv(
                "WHISPER_COMPUTE_TYPE",
                str(_cfg_get(cfg, "whisper", "compute_type", cls.whisper_compute_type)),
            ),
            video_codec=os.getenv(
                "VIDEO_CODEC", str(_cfg_get(cfg, "video", "codec", cls.video_codec))
            ).lower(),
            clip_layout=os.getenv(
                "CLIP_LAYOUT", str(_cfg_get(cfg, "video", "clip_layout", cls.clip_layout))
            )
            .strip()
            .lower(),
            ffmpeg_bin=os.getenv(
                "FFMPEG_BIN", str(_cfg_get(cfg, "video", "ffmpeg_bin", cls.ffmpeg_bin))
            ),
            ffprobe_bin=os.getenv(
                "FFPROBE_BIN", str(_cfg_get(cfg, "video", "ffprobe_bin", cls.ffprobe_bin))
            ),
            tts_backend=os.getenv(
                "TTS_BACKEND", str(_cfg_get(cfg, "tts", "backend", cls.tts_backend))
            )
            .strip()
            .lower(),
            edge_tts_voice=os.getenv(
                "EDGE_TTS_VOICE",
                str(_cfg_get(cfg, "tts", "edge_voice", cls.edge_tts_voice)),
            ).strip(),
            edge_tts_rate=os.getenv(
                "EDGE_TTS_RATE", str(_cfg_get(cfg, "tts", "edge_rate", cls.edge_tts_rate))
            ).strip(),
            piper_bin=os.getenv(
                "PIPER_BIN", str(_cfg_get(cfg, "tts", "piper_bin", cls.piper_bin))
            ),
            piper_model_path=os.getenv(
                "PIPER_MODEL_PATH",
                str(_cfg_get(cfg, "tts", "piper_model_path", cls.piper_model_path)),
            ),
            own_input_dir=Path(
                os.getenv("OWN_INPUT_DIR", str(_cfg_get(cfg, "paths", "own_input_dir", "./inbox/own")))
            ),
            clip_input_dir=Path(
                os.getenv("CLIP_INPUT_DIR", str(_cfg_get(cfg, "paths", "clip_input_dir", "./inbox/clips")))
            ),
            streamers_input_dir=Path(
                os.getenv(
                    "STREAMERS_INPUT_DIR",
                    str(_cfg_get(cfg, "paths", "streamers_input_dir", "./inbox/streamers")),
                )
            ),
            output_dir=Path(
                os.getenv("OUTPUT_DIR", str(_cfg_get(cfg, "paths", "output_dir", "./rendered_shorts")))
            ),
            quarantine_dir=Path(
                os.getenv("QUARANTINE_DIR", str(_cfg_get(cfg, "paths", "quarantine_dir", "./quarantine")))
            ),
            db_path=Path(
                os.getenv("DB_PATH", str(_cfg_get(cfg, "paths", "db_path", "./data/agent_state.db")))
            ),
            character_bible_path=Path(
                os.getenv(
                    "CHARACTER_BIBLE_PATH",
                    str(_cfg_get(cfg, "paths", "character_bible_path", "./character_bible.json")),
                )
            ),
            comedy_bible_path=Path(
                os.getenv(
                    "COMEDY_BIBLE_PATH",
                    str(_cfg_get(cfg, "paths", "comedy_bible_path", "./comedy_bible.json")),
                )
            ),
            profiles_path=Path(
                os.getenv("PROFILES_PATH", str(_cfg_get(cfg, "paths", "profiles_path", "./profiles.json")))
            ),
            streamers_path=Path(
                os.getenv("STREAMERS_PATH", str(_cfg_get(cfg, "paths", "streamers_path", "./streamers.json")))
            ),
            bgm_dir=Path(
                os.getenv("BGM_DIR", str(_cfg_get(cfg, "paths", "bgm_dir", "./assets/bgm")))
            ),
            commercial_safe_mode=commercial_safe_mode,
            sdxl_model_id=resolved_model_id,
            sdxl_steps=resolved_steps,
            sdxl_guidance_scale=resolved_guidance,
            sdxl_width=resolved_width,
            sdxl_height=resolved_height,
            trend_cache_ttl_hours=int(
                os.getenv(
                    "TREND_CACHE_TTL_HOURS",
                    str(_cfg_get(cfg, "youtube", "trend_cache_ttl_hours", cls.trend_cache_ttl_hours)),
                )
            ),
            max_daily_trend_searches=int(
                os.getenv(
                    "MAX_DAILY_TREND_SEARCHES",
                    str(_cfg_get(cfg, "youtube", "max_daily_trend_searches", cls.max_daily_trend_searches)),
                )
            ),
            max_short_duration_sec=float(
                os.getenv(
                    "MAX_SHORT_DURATION_SEC",
                    str(_cfg_get(cfg, "compliance", "max_short_duration_sec", cls.max_short_duration_sec)),
                )
            ),
            min_clip_commentary_ratio=float(
                os.getenv(
                    "MIN_CLIP_COMMENTARY_RATIO",
                    str(_cfg_get(cfg, "compliance", "min_clip_commentary_ratio", cls.min_clip_commentary_ratio)),
                )
            ),
            max_title_similarity=float(
                os.getenv(
                    "MAX_TITLE_SIMILARITY",
                    str(_cfg_get(cfg, "compliance", "max_title_similarity", cls.max_title_similarity)),
                )
            ),
            min_compliance_score=int(
                os.getenv(
                    "MIN_COMPLIANCE_SCORE",
                    str(_cfg_get(cfg, "compliance", "min_compliance_score", cls.min_compliance_score)),
                )
            ),
            default_contains_synthetic_media=_as_bool(
                os.getenv("DEFAULT_CONTAINS_SYNTHETIC_MEDIA"),
                _as_bool(_cfg_get(cfg, "compliance", "default_contains_synthetic_media", False), False),
            ),
            youtube_client_secrets=Path(
                os.getenv(
                    "YOUTUBE_CLIENT_SECRETS",
                    str(_cfg_get(cfg, "youtube", "client_secrets", "./secrets/client_secrets.json")),
                )
            ),
            youtube_token_path=Path(
                os.getenv(
                    "YOUTUBE_TOKEN_PATH",
                    str(_cfg_get(cfg, "youtube", "token_path", "./secrets/token.json")),
                )
            ),
            youtube_category_id=os.getenv(
                "YOUTUBE_CATEGORY_ID",
                str(_cfg_get(cfg, "youtube", "category_id", cls.youtube_category_id)),
            ),
            youtube_default_language=os.getenv(
                "YOUTUBE_DEFAULT_LANGUAGE",
                str(_cfg_get(cfg, "youtube", "default_language", cls.youtube_default_language)),
            ),
            schedule_timezone_offset=os.getenv(
                "SCHEDULE_TIMEZONE_OFFSET",
                str(_cfg_get(cfg, "youtube", "schedule_timezone_offset", cls.schedule_timezone_offset)),
            ),
            schedule_slots_local=slots or ["11:00", "17:30", "21:00"],
            max_daily_api_uploads=int(
                os.getenv(
                    "MAX_DAILY_API_UPLOADS",
                    str(_cfg_get(cfg, "youtube", "max_daily_api_uploads", cls.max_daily_api_uploads)),
                )
            ),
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
