"""Local LLM SEO packager and optimal publish-slot scheduler for YouTube Shorts."""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from typing import Iterable, List

from .config import Settings
from .llm_client import LocalLLMClient, LocalLLMError
from .state import AgentState, SEOPackage


def _parse_utc_offset(offset_str: str) -> timezone:
    sign = 1 if not offset_str.startswith("-") else -1
    clean = offset_str.lstrip("+-")
    hours_s, mins_s = clean.split(":")
    return timezone(sign * timedelta(hours=int(hours_s), minutes=int(mins_s)))


def format_shorts_title(raw_title: str, max_total_chars: int = 100) -> str:
    """Places #Shorts cleanly at the END of the title so the hook leads on mobile."""
    cleaned = re.sub(r"(?i)#\s*shorts\b", "", raw_title or "")
    cleaned = " ".join(cleaned.split()).strip(" -|:#")
    if not cleaned:
        cleaned = "Must-See Moment"
    suffix = " #Shorts"
    max_body = max(12, int(max_total_chars) - len(suffix))
    if len(cleaned) <= max_body:
        return f"{cleaned}{suffix}"
    words = cleaned.split()
    kept: List[str] = []
    for w in words:
        cand = " ".join([*kept, w])
        if len(cand) <= max_body:
            kept.append(w)
        else:
            break
    body = " ".join(kept) if kept else cleaned[:max_body].rstrip()
    body = body.rstrip(" ,;:-|") or cleaned[:max_body].rstrip()
    return f"{body}{suffix}"


def extract_streamer_name(state: AgentState) -> str:
    """Resolves streamer creator name from AgentState or source attribution."""
    if getattr(state, "creator_name", "").strip():
        return state.creator_name.strip()
    attribution = state.source_attribution or (
        state.transform_plan.source_attribution if state.transform_plan else ""
    )
    match = re.search(r"Original stream moment by ([^—\-\n]+)", attribution or "", re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return ""


def format_streamer_shorts_title(
    raw_title: str,
    streamer_name: str,
    fallback_hook: str = "Instantly Regretted This...",
    max_total_chars: int = 55,
) -> str:
    """Formats a <=55 char mobile-safe streamer title starting with streamer name + tension + #Shorts."""
    cleaned = re.sub(r"(?i)#\s*shorts\b", "", raw_title or "")
    # Strip accidental CJK characters from bilingual local LLMs
    cleaned = re.sub(r"[\u3000-\u9fff\uf900-\ufaff]+", " ", cleaned)
    cleaned = " ".join(cleaned.split()).strip(" -|:#")
    creator = " ".join((streamer_name or "").split()).strip()
    hook = re.sub(r"[\u3000-\u9fff\uf900-\ufaff]+", " ", fallback_hook or "")
    hook = " ".join(hook.split()).strip(" -|:#") or "Instantly Regretted This..."

    if creator:
        if not cleaned:
            cleaned = f"{creator} {hook}"
        elif not cleaned.lower().startswith(creator.lower()):
            cleaned = f"{creator} {cleaned}"
        else:
            rest = cleaned[len(creator) :].lstrip(" -|:")
            cleaned = f"{creator} {rest}".strip() if rest else f"{creator} {hook}"

    return format_shorts_title(cleaned, max_total_chars=max_total_chars)


def compute_next_publish_slot_utc(
    slots_local: List[str],
    tz_offset: str,
    already_scheduled_utc: Iterable[str],
    now_utc: datetime | None = None,
    min_lead_minutes: int = 30,
) -> str:
    """Finds the next open local publishing slot and returns an ISO-8601 UTC string."""
    tz = _parse_utc_offset(tz_offset)
    now = (now_utc or datetime.now(timezone.utc)).astimezone(tz)
    earliest = now + timedelta(minutes=min_lead_minutes)
    taken = set(already_scheduled_utc)

    parsed_slots = []
    for slot in slots_local:
        hh, mm = slot.split(":")
        parsed_slots.append((int(hh), int(mm)))
    parsed_slots.sort()

    for day_offset in range(0, 60):
        day = (now + timedelta(days=day_offset)).date()
        for hh, mm in parsed_slots:
            cand_local = datetime(day.year, day.month, day.day, hh, mm, 0, tzinfo=tz)
            if cand_local < earliest:
                continue
            cand_utc_str = cand_local.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            if cand_utc_str not in taken:
                return cand_utc_str

    fallback = (earliest + timedelta(hours=1)).astimezone(timezone.utc)
    return fallback.strftime("%Y-%m-%dT%H:%M:%SZ")


class SEOPackager:
    def __init__(self, settings: Settings, llm: LocalLLMClient) -> None:
        self.settings = settings
        self.llm = llm

    def build_package(
        self,
        state: AgentState,
        analytics_hint: str,
        already_scheduled_utc: Iterable[str],
    ) -> SEOPackage:
        transcript_preview = " ".join(seg.text for seg in state.transcript)[:1400]
        commentary = state.transform_plan.commentary_script if state.transform_plan else ""
        attribution = state.source_attribution or (
            state.transform_plan.source_attribution if state.transform_plan else ""
        )

        streamer_name = extract_streamer_name(state)
        is_streamer = (
            state.episode_genre == "streamer_clip"
            or (state.profile == "streamers" and state.source_kind == "clip")
            or bool(streamer_name)
        )
        top_headline = state.transform_plan.intro_hook_text if state.transform_plan else ""

        if is_streamer:
            system_prompt = (
                "You are a viral YouTube Shorts growth strategist for streamer reaction clips. "
                "Generate high-CTR, non-clickbait SEO metadata. "
                "Rules: write strictly in English (no non-English/CJK characters); title MUST start with "
                "the streamer's name followed by immediate tension "
                "(e.g., 'IShowSpeed Instantly Regretted This... #Shorts'), MUST stay <= 55 chars total "
                "including ' #Shorts' at the end so it never cuts off on mobile Shorts feeds; "
                "description must be concise and authentic; tags must be 5-10 relevant keywords. "
                "Return JSON with keys: title, description, tags (list)."
            )
            user_prompt = (
                f"Source kind: {state.source_kind}\n"
                f"Streamer name: {streamer_name or 'Creator'}\n"
                f"Top headline: {top_headline}\n"
                f"Hook idea: {state.selected_clip.hook_title if state.selected_clip else state.source_path.stem}\n"
                f"Transcript excerpt: {transcript_preview}\n"
                f"Commentary: {commentary}\n"
                f"Recent channel analytics insight: {analytics_hint}\n"
            )
        else:
            system_prompt = (
                "You are a YouTube Shorts growth strategist. Generate high-CTR, non-clickbait SEO metadata. "
                "Rules: title must be <= 88 chars with the curiosity hook FIRST and #Shorts at the END; "
                "description must be concise and authentic; tags must be 5-10 relevant keywords. "
                "Return JSON with keys: title, description, tags (list)."
            )
            user_prompt = (
                f"Source kind: {state.source_kind}\n"
                f"Hook idea: {state.selected_clip.hook_title if state.selected_clip else state.source_path.stem}\n"
                f"Transcript excerpt: {transcript_preview}\n"
                f"Commentary: {commentary}\n"
                f"Recent channel analytics insight: {analytics_hint}\n"
            )

        try:
            data = self.llm.chat_json(system_prompt, user_prompt, temperature=0.5)
            raw_title = str(data.get("title", "")).strip()
            description = str(data.get("description", "")).strip()
            tags = [str(t).strip() for t in data.get("tags", []) if str(t).strip()][:12]
        except LocalLLMError:
            base_name = (
                state.selected_clip.hook_title
                if state.selected_clip
                else state.source_path.stem.replace("_", " ").title()
            )
            raw_title = f"{streamer_name} {base_name}".strip() if is_streamer and streamer_name else base_name
            description = commentary or f"Breakdown of {base_name}."
            tags = ["Shorts", "breakdown", "explained"]

        if is_streamer:
            title = format_streamer_shorts_title(
                raw_title,
                streamer_name=streamer_name,
                fallback_hook=top_headline or "Instantly Regretted This...",
                max_total_chars=55,
            )
        else:
            title = format_shorts_title(raw_title)

        if state.source_kind == "clip" and attribution:
            if attribution.lower() not in description.lower():
                description = f"{description}\n\nSource & commentary context: {attribution}".strip()

        publish_at_utc = compute_next_publish_slot_utc(
            slots_local=self.settings.schedule_slots_local,
            tz_offset=self.settings.schedule_timezone_offset,
            already_scheduled_utc=already_scheduled_utc,
        )

        return SEOPackage(
            title=title,
            description=description,
            tags=tags,
            category_id=self.settings.youtube_category_id,
            default_language=self.settings.youtube_default_language,
            scheduled_publish_at_utc=publish_at_utc,
        )

    def build_kids_package(
        self,
        state: AgentState,
        analytics_hint: str,
        already_scheduled_utc: Iterable[str],
    ) -> SEOPackage:
        plan = state.kids_plan
        narration = " ".join(s.narration for s in plan.scenes) if plan else ""
        title_idea = plan.title_idea if plan else state.source_path.stem.replace("_", " ").title()
        takeaway = plan.learning_takeaway if plan else ""

        system_prompt = (
            "You are a family-friendly YouTube Kids & Education Shorts strategist. "
            "Generate warm, truthful, parent-approved SEO metadata. "
            "Rules: title must be <= 88 chars with the hook FIRST and #Shorts at the END; "
            "description must highlight the learning takeaway clearly; tags must be 5-10 kid-safe educational keywords. "
            "Return JSON with keys: title, description, tags (list)."
        )
        user_prompt = (
            f"Genre: {plan.genre if plan else 'fun_fact'}\n"
            f"Episode title idea: {title_idea}\n"
            f"Learning takeaway: {takeaway}\n"
            f"Story narration: {narration[:1200]}\n"
            f"Channel insight: {analytics_hint}\n"
        )
        try:
            data = self.llm.chat_json(system_prompt, user_prompt, temperature=0.5)
            raw_title = str(data.get("title", "")).strip()
            description = str(data.get("description", "")).strip()
            tags = [str(t).strip() for t in data.get("tags", []) if str(t).strip()][:12]
        except LocalLLMError:
            raw_title = title_idea
            description = f"{takeaway}\n\nJoin Milo & Pip for more bite-sized stories and science facts!"
            tags = ["KidsLearning", "KidsStories", "ScienceForKids", "MiloAndPip", "Shorts"]

        title = format_shorts_title(raw_title or title_idea)

        if takeaway and takeaway.lower() not in description.lower():
            description = f"{description}\n\nToday's takeaway: {takeaway}".strip()

        publish_at_utc = compute_next_publish_slot_utc(
            slots_local=self.settings.schedule_slots_local,
            tz_offset=self.settings.schedule_timezone_offset,
            already_scheduled_utc=already_scheduled_utc,
        )
        return SEOPackage(
            title=title,
            description=description,
            tags=tags,
            category_id="27",  # Education
            default_language=self.settings.youtube_default_language,
            scheduled_publish_at_utc=publish_at_utc,
        )

    def build_comedy_package(
        self,
        state: AgentState,
        analytics_hint: str,
        already_scheduled_utc: Iterable[str],
    ) -> SEOPackage:
        plan = state.kids_plan
        narration = " ".join(s.narration for s in plan.scenes) if plan else ""
        title_idea = plan.title_idea if plan else "Judge Jumbo's Jungle Pitch"
        punchline = plan.learning_takeaway if plan else ""

        system_prompt = (
            "You are a viral YouTube Shorts comedy strategist for an original 3D animated animal skit "
            "series 'Judge Jumbo's Jungle Pitch'. "
            "Rules: title must be <= 88 chars with the comedic hook FIRST and #Shorts at the END; "
            "description should tease the startup pitch without spoiling the twist; tags must be 5-10 comedy animation tags. "
            "Return JSON with keys: title, description, tags (list)."
        )
        user_prompt = (
            f"Episode title idea: {title_idea}\n"
            f"Skit dialogue: {narration[:1200]}\n"
            f"Punchline vibe: {punchline}\n"
            f"Channel insight: {analytics_hint}\n"
        )
        try:
            data = self.llm.chat_json(system_prompt, user_prompt, temperature=0.6)
            raw_title = str(data.get("title", "")).strip()
            description = str(data.get("description", "")).strip()
            tags = [str(t).strip() for t in data.get("tags", []) if str(t).strip()][:12]
        except LocalLLMError:
            raw_title = title_idea
            description = f"{title_idea} — Judge Jumbo hears another absurd startup pitch!"
            tags = ["JudgeJumbo", "3DAnimation", "AnimalComedy", "ComedyShorts", "Shorts"]

        title = format_shorts_title(raw_title or title_idea)
        publish_at_utc = compute_next_publish_slot_utc(
            slots_local=self.settings.schedule_slots_local,
            tz_offset=self.settings.schedule_timezone_offset,
            already_scheduled_utc=already_scheduled_utc,
        )
        return SEOPackage(
            title=title,
            description=description,
            tags=tags,
            category_id=self.settings.youtube_category_id or "23",
            default_language=self.settings.youtube_default_language,
            scheduled_publish_at_utc=publish_at_utc,
        )
