"""SQLite state store for upload history, daily quota tracking, trend cache, and analytics."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from .state import AgentState


class AnalyticsStore:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    created_at_utc TEXT NOT NULL,
                    source_path TEXT NOT NULL,
                    source_kind TEXT NOT NULL,
                    status TEXT NOT NULL,
                    title TEXT,
                    rendered_path TEXT,
                    duration_sec REAL,
                    compliance_passed INTEGER,
                    compliance_score INTEGER,
                    transformative_ratio REAL,
                    contains_synthetic_media INTEGER,
                    scheduled_publish_at_utc TEXT,
                    youtube_video_id TEXT,
                    audit_json TEXT,
                    episode_genre TEXT,
                    made_for_kids INTEGER DEFAULT 0,
                    profile TEXT DEFAULT 'default'
                );

                CREATE TABLE IF NOT EXISTS video_metrics (
                    youtube_video_id TEXT PRIMARY KEY,
                    updated_at_utc TEXT NOT NULL,
                    views INTEGER DEFAULT 0,
                    likes INTEGER DEFAULT 0,
                    avg_view_duration_sec REAL DEFAULT 0.0,
                    avg_view_percentage REAL DEFAULT 0.0
                );

                CREATE TABLE IF NOT EXISTS trend_cache (
                    query_key TEXT PRIMARY KEY,
                    fetched_at_utc TEXT NOT NULL,
                    topics_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS processed_sources (
                    source_url TEXT PRIMARY KEY,
                    creator TEXT NOT NULL,
                    processed_at_utc TEXT NOT NULL
                );
                """
            )
            # Safe migration for existing agent_state.db files
            cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(jobs)").fetchall()
            }
            if "episode_genre" not in cols:
                conn.execute("ALTER TABLE jobs ADD COLUMN episode_genre TEXT")
            if "made_for_kids" not in cols:
                conn.execute("ALTER TABLE jobs ADD COLUMN made_for_kids INTEGER DEFAULT 0")
            if "profile" not in cols:
                conn.execute("ALTER TABLE jobs ADD COLUMN profile TEXT DEFAULT 'default'")

    def save_job(self, state: AgentState) -> None:
        now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        genre = state.episode_genre or (state.kids_plan.genre if state.kids_plan else "")
        made_for_kids = int(bool(state.made_for_kids))
        profile = state.profile or "default"
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO jobs (
                    job_id, created_at_utc, source_path, source_kind, status,
                    title, rendered_path, duration_sec,
                    compliance_passed, compliance_score, transformative_ratio,
                    contains_synthetic_media, scheduled_publish_at_utc,
                    youtube_video_id, audit_json, episode_genre, made_for_kids, profile
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    state.job_id,
                    now_utc,
                    str(state.source_path),
                    state.source_kind,
                    state.status,
                    state.seo.title if state.seo else None,
                    str(state.rendered_video_path) if state.rendered_video_path else None,
                    state.rendered_duration_sec,
                    int(state.compliance.passed) if state.compliance else None,
                    state.compliance.score if state.compliance else None,
                    state.compliance.transformative_ratio if state.compliance else None,
                    int(state.compliance.contains_synthetic_media) if state.compliance else 0,
                    state.seo.scheduled_publish_at_utc if state.seo else None,
                    state.youtube_video_id,
                    json.dumps(state.audit_log),
                    genre or None,
                    made_for_kids,
                    profile,
                ),
            )

    def get_recent_titles(self, limit: int = 50) -> List[str]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT title FROM jobs WHERE title IS NOT NULL ORDER BY created_at_utc DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [r["title"] for r in rows]

    def get_recent_episode_genres(self, limit: int = 10) -> List[str]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT episode_genre FROM jobs WHERE episode_genre IS NOT NULL "
                "ORDER BY created_at_utc DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [r["episode_genre"] for r in rows if r["episode_genre"]]

    def get_cached_trends(self, query_key: str, ttl_hours: int = 24) -> Optional[List[Dict[str, Any]]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT fetched_at_utc, topics_json FROM trend_cache WHERE query_key = ?",
                (query_key,),
            ).fetchone()
        if not row:
            return None
        try:
            fetched = datetime.strptime(row["fetched_at_utc"], "%Y-%m-%dT%H:%M:%SZ").replace(
                tzinfo=timezone.utc
            )
            if datetime.now(timezone.utc) - fetched > timedelta(hours=ttl_hours):
                return None
            parsed = json.loads(row["topics_json"])
            return parsed if isinstance(parsed, list) else None
        except Exception:
            return None

    def save_cached_trends(self, query_key: str, topics: List[Dict[str, Any]]) -> None:
        now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO trend_cache (query_key, fetched_at_utc, topics_json) "
                "VALUES (?, ?, ?)",
                (query_key, now_utc, json.dumps(topics)),
            )

    def is_source_processed(self, source_url: str) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM processed_sources WHERE source_url = ?",
                (source_url,),
            ).fetchone()
        return row is not None

    def mark_source_processed(self, source_url: str, creator: str) -> None:
        now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO processed_sources (source_url, creator, processed_at_utc) "
                "VALUES (?, ?, ?)",
                (source_url, creator, now_utc),
            )

    def get_creator_last_processed(self) -> Dict[str, str]:
        """Returns {creator: latest_processed_at_utc} for fair streamer rotation."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT creator, MAX(processed_at_utc) AS last_at "
                "FROM processed_sources GROUP BY creator"
            ).fetchall()
        return {str(r["creator"]): str(r["last_at"]) for r in rows if r["creator"]}

    def get_retention_rows(self, profile: str = "") -> List[Dict[str, Any]]:
        with self._connect() as conn:
            if profile and profile != "default":
                rows = conn.execute(
                    """
                    SELECT j.title, j.episode_genre, j.profile,
                           m.youtube_video_id, m.views, m.likes,
                           m.avg_view_duration_sec, m.avg_view_percentage
                    FROM video_metrics m
                    LEFT JOIN jobs j ON j.youtube_video_id = m.youtube_video_id
                    WHERE j.profile = ? OR j.profile IS NULL
                    ORDER BY m.avg_view_percentage DESC, m.views DESC
                    """,
                    (profile,),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT j.title, j.episode_genre, j.profile,
                           m.youtube_video_id, m.views, m.likes,
                           m.avg_view_duration_sec, m.avg_view_percentage
                    FROM video_metrics m
                    LEFT JOIN jobs j ON j.youtube_video_id = m.youtube_video_id
                    ORDER BY m.avg_view_percentage DESC, m.views DESC
                    """
                ).fetchall()
        return [dict(r) for r in rows]

    def count_trend_fetches_today_utc(self) -> int:
        today_prefix = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM trend_cache WHERE fetched_at_utc LIKE ?",
                (f"{today_prefix}%",),
            ).fetchone()
        return int(row["cnt"]) if row else 0

    def get_scheduled_slots_utc(self) -> List[str]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT scheduled_publish_at_utc FROM jobs "
                "WHERE scheduled_publish_at_utc IS NOT NULL AND status IN ('scheduled', 'dry_run_scheduled')"
            ).fetchall()
        return [r["scheduled_publish_at_utc"] for r in rows]

    def count_uploads_today_utc(self) -> int:
        today_prefix = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM jobs "
                "WHERE youtube_video_id IS NOT NULL AND created_at_utc LIKE ?",
                (f"{today_prefix}%",),
            ).fetchone()
        return int(row["cnt"]) if row else 0

    def upsert_metrics(
        self,
        youtube_video_id: str,
        views: int,
        likes: int,
        avg_view_duration_sec: float,
        avg_view_percentage: float,
    ) -> None:
        now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO video_metrics (
                    youtube_video_id, updated_at_utc, views, likes,
                    avg_view_duration_sec, avg_view_percentage
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    youtube_video_id,
                    now_utc,
                    views,
                    likes,
                    avg_view_duration_sec,
                    avg_view_percentage,
                ),
            )

    def get_analytics_prompt_hint(self, top_n: int = 5) -> str:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT j.title, m.views, m.avg_view_percentage
                FROM video_metrics m
                JOIN jobs j ON j.youtube_video_id = m.youtube_video_id
                ORDER BY m.avg_view_percentage DESC, m.views DESC
                LIMIT ?
                """,
                (top_n,),
            ).fetchall()
        if not rows:
            return "No prior channel analytics yet; prioritize a 2-second curiosity hook and clear payoff."
        summary = "; ".join(
            f"'{r['title']}' ({r['views']} views, {r['avg_view_percentage']:.0f}% retention)"
            for r in rows
        )
        return f"Top-performing recent Shorts: {summary}"

    def list_jobs(self, limit: int = 20) -> List[Dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT job_id, profile, source_kind, episode_genre, made_for_kids, status, title, "
                "compliance_score, scheduled_publish_at_utc, youtube_video_id FROM jobs "
                "ORDER BY created_at_utc DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def list_jobs_filtered(
        self,
        profile: str = "",
        status: str = "",
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        clauses: List[str] = []
        params: List[Any] = []
        if profile.strip():
            clauses.append("profile = ?")
            params.append(profile.strip())
        if status.strip():
            clauses.append("status = ?")
            params.append(status.strip())
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(max(1, int(limit)))
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT job_id, created_at_utc, profile, source_path, source_kind, episode_genre, "
                "made_for_kids, status, title, rendered_path, duration_sec, compliance_passed, "
                "compliance_score, transformative_ratio, contains_synthetic_media, "
                f"scheduled_publish_at_utc, youtube_video_id FROM jobs {where_sql} "
                "ORDER BY created_at_utc DESC LIMIT ?",
                params,
            ).fetchall()
        return [dict(r) for r in rows]

    def get_dashboard_stats(self) -> Dict[str, Any]:
        today_prefix = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_jobs,
                    SUM(CASE WHEN status IN ('scheduled', 'dry_run_scheduled') THEN 1 ELSE 0 END) AS scheduled_count,
                    SUM(CASE WHEN status = 'quarantined' THEN 1 ELSE 0 END) AS quarantined_count,
                    AVG(compliance_score) AS avg_compliance_score
                FROM jobs
                """
            ).fetchone()
            today_row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM jobs WHERE youtube_video_id IS NOT NULL AND created_at_utc LIKE ?",
                (f"{today_prefix}%",),
            ).fetchone()
            scheduled_today_row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM jobs WHERE status = 'scheduled' AND scheduled_publish_at_utc LIKE ?",
                (f"{today_prefix}%",),
            ).fetchone()
        avg_score = row["avg_compliance_score"] if row and row["avg_compliance_score"] is not None else 0.0
        return {
            "total_jobs": int(row["total_jobs"] or 0) if row else 0,
            "scheduled_count": int(row["scheduled_count"] or 0) if row else 0,
            "quarantined_count": int(row["quarantined_count"] or 0) if row else 0,
            "avg_compliance_score": round(float(avg_score), 1),
            "uploads_today_utc": int(today_row["cnt"] or 0) if today_row else 0,
            "scheduled_today_utc": int(scheduled_today_row["cnt"] or 0) if scheduled_today_row else 0,
        }
