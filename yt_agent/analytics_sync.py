"""YouTube Analytics API v2 retention sync and prompt feedback generator."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from .analytics_store import AnalyticsStore
from .config import Settings
from .youtube_uploader import YouTubeUploader


class YouTubeAnalyticsSync:
    """Syncs per-video retention metrics via YouTube Analytics API v2 (reports.query)."""

    def __init__(
        self,
        settings: Settings,
        store: AnalyticsStore,
        uploader: Optional[YouTubeUploader] = None,
    ) -> None:
        self.settings = settings
        self.store = store
        self.uploader = uploader or YouTubeUploader(settings)

    def _get_analytics_service(self):
        from googleapiclient.discovery import build

        creds = self.uploader.get_credentials()
        return build("youtubeAnalytics", "v2", credentials=creds)

    def ingest_report_response(self, response: Dict[str, Any]) -> int:
        """Parses a YouTube Analytics reports.query JSON payload into SQLite video_metrics."""
        headers = [col.get("name", "") for col in response.get("columnHeaders", [])]
        rows = response.get("rows", []) or []
        idx = {name: i for i, name in enumerate(headers)}
        required = {"video", "views", "likes", "averageViewDuration", "averageViewPercentage"}
        if not required.issubset(idx.keys()):
            return 0

        count = 0
        for row in rows:
            try:
                vid = str(row[idx["video"]]).strip()
                if not vid:
                    continue
                views = int(row[idx["views"]] or 0)
                likes = int(row[idx["likes"]] or 0)
                avg_dur = float(row[idx["averageViewDuration"]] or 0.0)
                avg_pct = float(row[idx["averageViewPercentage"]] or 0.0)
            except (IndexError, TypeError, ValueError):
                continue

            self.store.upsert_metrics(
                youtube_video_id=vid,
                views=views,
                likes=likes,
                avg_view_duration_sec=avg_dur,
                avg_view_percentage=avg_pct,
            )
            count += 1
        return count

    def sync_channel_metrics(self, days: int = 28, service: Any = None) -> int:
        """Queries YouTube Analytics API v2 for recent video performance and stores it."""
        end_date = datetime.now(timezone.utc).date()
        start_date = end_date - timedelta(days=max(1, days))

        client = service or self._get_analytics_service()
        response = (
            client.reports()
            .query(
                ids="channel==MINE",
                startDate=start_date.strftime("%Y-%m-%d"),
                endDate=end_date.strftime("%Y-%m-%d"),
                dimensions="video",
                metrics="views,likes,averageViewDuration,averageViewPercentage",
                sort="-views",
                maxResults=50,
            )
            .execute()
        )
        return self.ingest_report_response(response)

    def build_retention_guidance(self, profile: str = "") -> str:
        """Summarizes top-3 retention winners and bottom-2 drop-offs for LLM prompt steering."""
        rows = self.store.get_retention_rows(profile=profile)
        if not rows:
            return (
                "No synced YouTube Analytics retention data yet; hook viewers in the first "
                "1.5 seconds with a clear visual payoff and tight pacing."
            )

        top_3 = rows[:3]
        winners_str = "; ".join(
            f"'{r.get('title') or r['youtube_video_id']}' "
            f"({r['avg_view_percentage']:.1f}% avg retention, {r['avg_view_duration_sec']:.1f}s, {r['views']} views)"
            for r in top_3
        )

        guidance = f"Top retention winners (emulate these hooks/topics): {winners_str}."
        if len(rows) >= 4:
            bottom_2 = sorted(rows, key=lambda r: (r["avg_view_percentage"], r["views"]))[:2]
            losers_str = "; ".join(
                f"'{r.get('title') or r['youtube_video_id']}' ({r['avg_view_percentage']:.1f}% retention)"
                for r in bottom_2
            )
            guidance += f" Lowest retention patterns (avoid slow intros/similar framing): {losers_str}."
        return guidance
