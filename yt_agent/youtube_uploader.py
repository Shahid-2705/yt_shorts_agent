"""YouTube Data API v3 OAuth 2.0 resumable uploader with auto-scheduled publishing."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from .config import Settings
from .state import SEOPackage

YOUTUBE_SCOPES = [
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/youtube.readonly",
    "https://www.googleapis.com/auth/yt-analytics.readonly",
]


def build_insert_body(
    seo: SEOPackage,
    contains_synthetic_media: bool,
    schedule_public: bool = True,
    made_for_kids: bool = False,
) -> Dict[str, Any]:
    """Constructs the YouTube Data API v3 videos.insert request body.

    Per YouTube Data API v3 docs, scheduled publishing requires:
      status.privacyStatus = "private" AND status.publishAt = "<ISO 8601 UTC>"
    YouTube automatically flips the video to public at publishAt.
    """
    status_block: Dict[str, Any] = {
        "privacyStatus": "private",
        "selfDeclaredMadeForKids": bool(made_for_kids),
        "containsSyntheticMedia": bool(contains_synthetic_media),
    }
    if schedule_public and seo.scheduled_publish_at_utc:
        status_block["publishAt"] = seo.scheduled_publish_at_utc

    return {
        "snippet": {
            "title": seo.title[:100],
            "description": seo.description[:5000],
            "tags": seo.tags[:15],
            "categoryId": seo.category_id,
            "defaultLanguage": seo.default_language,
        },
        "status": status_block,
    }


class YouTubeUploader:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._service = None

    def get_credentials(self):
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials
        from google_auth_oauthlib.flow import InstalledAppFlow

        creds = None
        token_path = self.settings.youtube_token_path
        secrets_path = self.settings.youtube_client_secrets

        if token_path.exists():
            creds = Credentials.from_authorized_user_file(str(token_path), YOUTUBE_SCOPES)

        if not creds or not creds.valid:
            if creds and creds.expired and creds.refresh_token:
                creds.refresh(Request())
            else:
                if not secrets_path.exists():
                    raise FileNotFoundError(
                        f"Missing OAuth client secrets at {secrets_path}. "
                        "Download Desktop App OAuth credentials from Google Cloud Console."
                    )
                flow = InstalledAppFlow.from_client_secrets_file(
                    str(secrets_path), YOUTUBE_SCOPES
                )
                creds = flow.run_local_server(port=0)
            token_path.parent.mkdir(parents=True, exist_ok=True)
            token_path.write_text(creds.to_json(), encoding="utf-8")
        return creds

    def _get_service(self):
        if self._service is not None:
            return self._service

        from googleapiclient.discovery import build

        creds = self.get_credentials()
        self._service = build("youtube", "v3", credentials=creds)
        return self._service

    def upload_scheduled_short(
        self,
        video_path: Path,
        seo: SEOPackage,
        contains_synthetic_media: bool,
        schedule_public: bool = True,
        made_for_kids: bool = False,
    ) -> str:
        """Uploads the rendered Short using resumable chunks and returns the video ID."""
        from googleapiclient.http import MediaFileUpload

        service = self._get_service()
        body = build_insert_body(
            seo=seo,
            contains_synthetic_media=contains_synthetic_media,
            schedule_public=schedule_public,
            made_for_kids=made_for_kids,
        )
        media = MediaFileUpload(
            str(video_path),
            mimetype="video/mp4",
            resumable=True,
            chunksize=4 * 1024 * 1024,
        )
        request = service.videos().insert(
            part="snippet,status",
            body=body,
            media_body=media,
        )

        response = None
        while response is None:
            _status, response = request.next_chunk()

        return str(response["id"])
