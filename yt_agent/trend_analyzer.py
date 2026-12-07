"""Kids trend analyzer combining YouTube Data API v3 search.list cache with character bible themes."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from .analytics_store import AnalyticsStore
from .compliance_gate import jaccard_similarity
from .config import Settings
from .state import EpisodeGenre, TrendTopic


def load_character_bible(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Missing character bible at {path}")
    return json.loads(path.read_text(encoding="utf-8"))


class KidsTrendAnalyzer:
    """Selects fresh, safe, high-engagement kids educational/moral themes."""

    def __init__(self, settings: Settings, store: AnalyticsStore) -> None:
        self.settings = settings
        self.store = store

    def resolve_genre(self, requested: str = "auto") -> EpisodeGenre:
        if requested in ("story", "fun_fact"):
            return requested  # type: ignore[return-value]
        recent = self.store.get_recent_episode_genres(limit=1)
        if recent and recent[0] == "fun_fact":
            return "story"
        return "fun_fact"

    def _fetch_youtube_kids_trends(self, query: str) -> List[Dict[str, Any]]:
        """Fetches recent kids educational Shorts topics via YouTube Data API v3 (24h cached)."""
        cached = self.store.get_cached_trends(
            query_key=query,
            ttl_hours=self.settings.trend_cache_ttl_hours,
        )
        if cached is not None:
            return cached

        if self.store.count_trend_fetches_today_utc() >= self.settings.max_daily_trend_searches:
            return []

        if not self.settings.youtube_token_path.exists():
            return []

        try:
            from google.oauth2.credentials import Credentials
            from googleapiclient.discovery import build
            from .youtube_uploader import YOUTUBE_SCOPES

            creds = Credentials.from_authorized_user_file(
                str(self.settings.youtube_token_path), YOUTUBE_SCOPES
            )
            if not creds or not creds.valid:
                return []
            service = build("youtube", "v3", credentials=creds)
            resp = (
                service.search()
                .list(
                    part="snippet",
                    q=query,
                    type="video",
                    videoDuration="short",
                    order="viewCount",
                    safeSearch="strict",
                    maxResults=8,
                )
                .execute()
            )
            items = resp.get("items", [])
            topics: List[Dict[str, Any]] = []
            for item in items:
                title = str(item.get("snippet", {}).get("title", "")).strip()
                cleaned = re.sub(r"#\w+", "", title).strip(" -|:")
                if len(cleaned) >= 12:
                    topics.append(
                        {
                            "topic": cleaned[:80],
                            "genre": "fun_fact",
                            "pillar": "trending_science",
                            "takeaway": f"Discover the fun science behind {cleaned[:60]}.",
                            "source": "youtube_trend",
                        }
                    )
            if topics:
                self.store.save_cached_trends(query, topics)
            return topics
        except Exception:
            return []

    def select_topic(self, genre: str = "auto", dry_run: bool = False) -> TrendTopic:
        bible = load_character_bible(self.settings.character_bible_path)
        target_genre = self.resolve_genre(genre)
        recent_titles = self.store.get_recent_titles(limit=50)

        candidates: List[Dict[str, Any]] = []
        if not dry_run:
            yt_query = (
                "kids moral story animation"
                if target_genre == "story"
                else "fun science facts for kids space animals dinosaurs"
            )
            candidates.extend(self._fetch_youtube_kids_trends(yt_query))

        curated = bible.get("curated_themes", [])
        matching_curated = [c for c in curated if c.get("genre") == target_genre]
        other_curated = [c for c in curated if c.get("genre") != target_genre]
        candidates.extend(matching_curated)
        candidates.extend(other_curated)

        for cand in candidates:
            topic_str = str(cand.get("topic", "")).strip()
            if not topic_str:
                continue
            too_similar = any(
                jaccard_similarity(topic_str, prev) >= self.settings.max_title_similarity
                for prev in recent_titles
            )
            if not too_similar:
                cand_genre: EpisodeGenre = (
                    "story" if cand.get("genre") == "story" else "fun_fact"
                )
                return TrendTopic(
                    topic=topic_str,
                    genre=target_genre if genre in ("story", "fun_fact") else cand_genre,
                    pillar=str(cand.get("pillar", "everyday_science")),
                    takeaway=str(cand.get("takeaway", "Curiosity helps us learn something new every day.")),
                    source=str(cand.get("source", "bible")),
                )

        # Final deterministic fallback if all curated themes were used
        suffix = len(recent_titles) + 1
        return TrendTopic(
            topic=f"Milo and Pip Wonder Mission #{suffix}",
            genre=target_genre,
            pillar="everyday_science",
            takeaway="Asking why is the first step to every great discovery.",
            source="fallback",
        )
