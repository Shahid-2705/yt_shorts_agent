"""Story planner converting kids trend topics + character bible into 6-7 scene storyboards."""

from __future__ import annotations

import hashlib
from typing import Any, Dict, List

from .config import Settings
from .llm_client import LocalLLMClient, LocalLLMError
from .state import KidsEpisodePlan, KidsScene, TrendTopic
from .trend_analyzer import load_character_bible

VALID_MOTIONS = ("zoom_in", "zoom_out", "pan_left", "pan_right")


def _episode_seed(topic: str) -> int:
    digest = hashlib.sha256(topic.encode("utf-8")).hexdigest()[:8]
    return int(digest, 16) % (2**31 - 1)


def _normalize_visual_prompt(
    raw_scene_desc: str,
    character_tokens: str,
    art_style: str,
) -> str:
    desc_words = " ".join(raw_scene_desc.split()).strip().split()[:22]
    desc = " ".join(desc_words)
    parts = [character_tokens]
    if desc:
        parts.append(desc)
    if art_style.lower() not in desc.lower():
        parts.append(art_style)
    return ", ".join(parts)


class KidsStoryPlanner:
    """Generates structured 6-7 scene KidsEpisodePlan via local LLM with offline fallback."""

    def __init__(self, settings: Settings, llm: LocalLLMClient) -> None:
        self.settings = settings
        self.llm = llm

    def build_plan(self, trend: TrendTopic, analytics_hint: str = "") -> KidsEpisodePlan:
        bible = load_character_bible(self.settings.character_bible_path)
        art_style = str(
            bible.get(
                "art_style_tokens",
                "3D Pixar-style storybook illustration, soft warm lighting, expressive eyes, vibrant child-friendly colors, clean background, no text, no watermark",
            )
        )
        characters = bible.get("characters", [])
        milo_tokens = (
            characters[0]["visual_tokens"]
            if len(characters) > 0
            else "Milo, a cute curious red panda explorer"
        )
        pip_tokens = (
            characters[1]["visual_tokens"]
            if len(characters) > 1
            else "Pip, a friendly glowing golden firefly scientist"
        )
        cast_summary = f"1) {milo_tokens}\n2) {pip_tokens}"

        system_prompt = (
            "You are an Emmy-winning children's educational animation writer (ages 5-9). "
            f"Write an original {trend.genre} YouTube Short episode featuring recurring characters Milo and Pip. "
            "Rules:\n"
            "- Return 6 or 7 sequential scenes.\n"
            "- Each scene narration MUST be 12 to 18 words, warm, upbeat, and easy for kids to follow.\n"
            "- Zero scary, violent, prank, or commercial/brand content.\n"
            "- Include a clear educational or moral learning_takeaway.\n"
            "- Return JSON with keys: title_idea (<= 75 chars), learning_takeaway (string), "
            "intro_hook_text (<= 38 chars), scenes (list of {scene_id, narration, visual_description, "
            "character, camera_motion}). camera_motion must be one of: zoom_in, zoom_out, pan_left, pan_right."
        )
        user_prompt = (
            f"Topic: {trend.topic}\n"
            f"Genre: {trend.genre}\n"
            f"Pillar: {trend.pillar}\n"
            f"Core takeaway: {trend.takeaway}\n"
            f"Recurring cast:\n{cast_summary}\n"
            f"Channel insight: {analytics_hint}"
        )

        scenes: List[KidsScene] = []
        title_idea = trend.topic
        takeaway = trend.takeaway
        intro_hook = trend.topic[:36].upper()

        try:
            data = self.llm.chat_json(system_prompt, user_prompt, temperature=0.55)
            title_idea = str(data.get("title_idea", trend.topic)).strip() or trend.topic
            takeaway = str(data.get("learning_takeaway", trend.takeaway)).strip() or trend.takeaway
            intro_hook = str(data.get("intro_hook_text", trend.topic[:36])).strip()[:38]
            raw_scenes = data.get("scenes", [])
            if isinstance(raw_scenes, list):
                for idx, item in enumerate(raw_scenes[:7], start=1):
                    if not isinstance(item, dict):
                        continue
                    narration = " ".join(str(item.get("narration", "")).split())
                    if not narration:
                        continue
                    char_choice = str(item.get("character", "Milo")).lower()
                    char_tok = pip_tokens if "pip" in char_choice and "milo" not in char_choice else milo_tokens
                    if "both" in char_choice or ("milo" in char_choice and "pip" in char_choice):
                        char_tok = f"{milo_tokens} together with {pip_tokens}"
                    vis_desc = str(item.get("visual_description", item.get("visual_prompt", "")))
                    motion = str(item.get("camera_motion", VALID_MOTIONS[(idx - 1) % 4])).strip()
                    if motion not in VALID_MOTIONS:
                        motion = VALID_MOTIONS[(idx - 1) % 4]
                    scenes.append(
                        KidsScene(
                            scene_id=idx,
                            narration=narration,
                            visual_prompt=_normalize_visual_prompt(vis_desc, char_tok, art_style),
                            camera_motion=motion,  # type: ignore[arg-type]
                        )
                    )
        except LocalLLMError:
            scenes = []

        if len(scenes) < 6:
            scenes = self._fallback_scenes(trend, milo_tokens, pip_tokens, art_style)

        return KidsEpisodePlan(
            topic=trend.topic,
            genre=trend.genre,
            title_idea=title_idea[:85],
            learning_takeaway=takeaway,
            intro_hook_text=intro_hook or "WONDER TIME WITH MILO!",
            scenes=scenes[:7],
            seed=_episode_seed(trend.topic),
        )

    @staticmethod
    def _fallback_scenes(
        trend: TrendTopic,
        milo_tokens: str,
        pip_tokens: str,
        art_style: str,
    ) -> List[KidsScene]:
        templates = [
            (
                f"Have you ever wondered about {trend.topic.lower()}? Milo and Pip are ready to explore!",
                f"{milo_tokens} looking excited in a sunny forest clearing with {pip_tokens}",
                "zoom_in",
            ),
            (
                "First, curious Milo packs his teal backpack and peers closely through his shiny explorer goggles.",
                f"{milo_tokens} adjusting goggles in a bright colorful meadow",
                "pan_right",
            ),
            (
                "Glowing little Pip flutters nearby, shining a warm golden light on a brand new clue.",
                f"{pip_tokens} hovering happily over glowing wildflowers",
                "zoom_out",
            ),
            (
                f"Look closely! {trend.takeaway}",
                f"{milo_tokens} and {pip_tokens} discovering a magical glowing wonder together",
                "zoom_in",
            ),
            (
                "Pip waves his tiny wings while Milo writes the amazing discovery inside his explorer notebook.",
                f"{milo_tokens} smiling while drawing in a tiny notebook beside {pip_tokens}",
                "pan_left",
            ),
            (
                "Every day brings something wonderful to learn when you stay curious and kind with friends!",
                f"{milo_tokens} and {pip_tokens} high-fiving under a warm golden rainbow sky",
                "zoom_out",
            ),
        ]
        return [
            KidsScene(
                scene_id=idx,
                narration=narr,
                visual_prompt=f"{vis}, {art_style}",
                camera_motion=mot,  # type: ignore[arg-type]
            )
            for idx, (narr, vis, mot) in enumerate(templates, start=1)
        ]
