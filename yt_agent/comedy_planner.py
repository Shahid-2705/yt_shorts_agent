"""Original 3D animal comedy episode planner ('Judge Jumbo's Jungle Pitch')."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List

from .compliance_gate import jaccard_similarity
from .config import Settings
from .llm_client import LocalLLMClient, LocalLLMError
from .state import KidsEpisodePlan, KidsScene

VALID_MOTIONS = ("zoom_in", "zoom_out", "pan_left", "pan_right")
DEFAULT_FORBIDDEN_TROPES = ("sheru", "lion", "white suit", "gangster", "boli", "auction")


def load_comedy_bible(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Missing comedy bible at {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _trim_words(text: str, max_words: int = 20) -> str:
    words = " ".join(text.split()).split()
    if len(words) <= max_words:
        return " ".join(words)
    out = " ".join(words[:max_words]).rstrip(",;:")
    if not out.endswith((".", "!", "?")):
        out += "."
    return out


def contains_forbidden_trope(text: str, tropes: Iterable[str] = DEFAULT_FORBIDDEN_TROPES) -> Optional[str]:
    lowered = text.lower()
    for trope in tropes:
        t = trope.strip().lower()
        if t and re.search(rf"\b{re.escape(t)}\b", lowered):
            return t
    return None


class ComedyEpisodePlanner:
    """Builds 7-8 scene, 30-45s 3-beat animal comedy skits with zero Sheru Bhai overlap."""

    def __init__(self, settings: Settings, llm: LocalLLMClient) -> None:
        self.settings = settings
        self.llm = llm

    def _select_premise(
        self, bible: Dict[str, Any], recent_titles: List[str]
    ) -> Dict[str, Any]:
        seeds = bible.get("premise_seeds", [])
        for seed in seeds:
            title = str(seed.get("title", "")).strip()
            if not title:
                continue
            if not any(
                jaccard_similarity(title, prev) >= self.settings.max_title_similarity
                for prev in recent_titles
            ):
                return seed
        idx = len(recent_titles) % max(1, len(seeds))
        return seeds[idx] if seeds else {
            "title": "The Jungle Cloud Subscription",
            "founder": "zippy",
            "setting": "Jungle Shark Tank pitch room",
            "hook": "Zippy pitches invisible Wi-Fi bananas for fifty thousand rupees.",
            "escalation": "He reveals you need three monthly subscriptions just to peel one.",
            "twist": "Jumbo hands him a real banana and asks for ninety percent equity.",
        }

    def build_plan(
        self,
        recent_titles: List[str],
        retention_guidance: str = "",
    ) -> KidsEpisodePlan:
        bible = load_comedy_bible(self.settings.comedy_bible_path)
        art_style = str(
            bible.get(
                "art_style_tokens",
                "3D stylized cartoon animation, cinematic warm studio rim lighting, expressive exaggerated facial reactions, clean background, no text, no watermark",
            )
        )
        forbidden = [str(t) for t in bible.get("forbidden_tropes", DEFAULT_FORBIDDEN_TROPES)]
        cast = bible.get("cast", {})
        jumbo_tokens = str(
            cast.get("jumbo", {}).get(
                "visual_tokens",
                "Jumbo, a street-smart Indian elephant investor in a royal-blue Nehru jacket and round gold spectacles",
            )
        )
        premise = self._select_premise(bible, recent_titles)
        founder_key = str(premise.get("founder", "zippy")).lower()
        founder_tokens = str(
            cast.get(founder_key, {}).get(
                "visual_tokens",
                "Zippy, a wide-eyed hyper-caffeinated squirrel CEO holding an espresso cup",
            )
        )

        system_prompt = (
            "You are a viral comedy animation writer for 'Judge Jumbo's Jungle Pitch'. "
            "Write a tight 30-45 second 3-beat comedy skit (Beat 1: Setup Hook, Beat 2: Absurd Escalation, "
            "Beat 3: Deadpan Punchline Twist) across 7 or 8 sequential scenes. "
            "STRICT RULES:\n"
            "- Each scene narration MUST be 14 to 20 words (punchy, snappy dialogue/narration).\n"
            "- Final scene must be Jumbo's deadpan punchline twist with camera_motion='zoom_in'.\n"
            "- NEVER include any lion, white gangster suit, gangster, or auction/boli tropes.\n"
            "Return JSON with keys: title_idea (<= 75 chars), punchline (string), "
            "intro_hook_text (<= 38 chars), scenes (list of {scene_id, character, narration, "
            "visual_description, camera_motion})."
        )
        user_prompt = (
            f"Premise title: {premise.get('title')}\n"
            f"Setting: {premise.get('setting')}\n"
            f"Beat 1 Hook: {premise.get('hook')}\n"
            f"Beat 2 Escalation: {premise.get('escalation')}\n"
            f"Beat 3 Twist: {premise.get('twist')}\n"
            f"Investor: {jumbo_tokens}\n"
            f"Founder: {founder_tokens}\n"
            f"Retention guidance: {retention_guidance}\n"
        )

        scenes: List[KidsScene] = []
        title_idea = str(premise.get("title", "Judge Jumbo's Jungle Pitch"))
        punchline = str(premise.get("twist", "Jumbo delivers a deadpan rejection."))
        intro_hook = title_idea[:36].upper()

        try:
            data = self.llm.chat_json(system_prompt, user_prompt, temperature=0.65)
            title_idea = str(data.get("title_idea", title_idea)).strip() or title_idea
            punchline = str(data.get("punchline", punchline)).strip() or punchline
            intro_hook = str(data.get("intro_hook_text", intro_hook)).strip()[:38]
            raw_scenes = data.get("scenes", [])
            if isinstance(raw_scenes, list):
                for idx, item in enumerate(raw_scenes[:8], start=1):
                    if not isinstance(item, dict):
                        continue
                    narr = _trim_words(str(item.get("narration", "")), max_words=20)
                    if not narr:
                        continue
                    char_raw = str(item.get("character", "jumbo")).lower()
                    if "jumbo" in char_raw and founder_key in char_raw:
                        char_tok = f"{jumbo_tokens} facing {founder_tokens}"
                    elif "jumbo" in char_raw:
                        char_tok = jumbo_tokens
                    else:
                        char_tok = founder_tokens
                    vis = " ".join(
                        str(item.get("visual_description", "")).split()[:20]
                    )
                    motion = str(item.get("camera_motion", VALID_MOTIONS[(idx - 1) % 4])).strip()
                    if motion not in VALID_MOTIONS:
                        motion = VALID_MOTIONS[(idx - 1) % 4]
                    scenes.append(
                        KidsScene(
                            scene_id=idx,
                            narration=narr,
                            visual_prompt=f"{char_tok}, {vis}, {art_style}" if vis else f"{char_tok}, {art_style}",
                            camera_motion=motion,  # type: ignore[arg-type]
                        )
                    )
        except LocalLLMError:
            scenes = []

        # Validate scene count & zero Sheru Bhai trope overlap
        combined = f"{title_idea} {punchline} " + " ".join(
            f"{s.narration} {s.visual_prompt}" for s in scenes
        )
        if len(scenes) < 7 or contains_forbidden_trope(combined, forbidden) is not None:
            scenes = self._fallback_7scene_skit(
                premise=premise,
                jumbo_tokens=jumbo_tokens,
                founder_tokens=founder_tokens,
                art_style=art_style,
            )
            title_idea = str(premise.get("title", "Judge Jumbo's Jungle Pitch"))
            punchline = str(premise.get("twist", "Jumbo delivers a deadpan rejection."))
            intro_hook = title_idea[:36].upper()
        else:
            # Punchy zoom-in on the twist beat
            scenes[-1].camera_motion = "zoom_in"

        seed = int(hashlib.sha256(title_idea.encode("utf-8")).hexdigest()[:8], 16) % (2**31 - 1)
        return KidsEpisodePlan(
            topic=str(premise.get("title", title_idea)),
            genre="comedy",
            title_idea=title_idea[:85],
            learning_takeaway=punchline,
            intro_hook_text=intro_hook or "JUDGE JUMBO'S PITCH!",
            scenes=scenes[:8],
            seed=seed,
        )

    @staticmethod
    def _fallback_7scene_skit(
        premise: Dict[str, Any],
        jumbo_tokens: str,
        founder_tokens: str,
        art_style: str,
    ) -> List[KidsScene]:
        setting = str(premise.get("setting", "Jungle Shark Tank studio"))
        hook = _trim_words(str(premise.get("hook", "")), 20)
        esc = _trim_words(str(premise.get("escalation", "")), 20)
        twist = _trim_words(str(premise.get("twist", "")), 20)

        rows = [
            (
                "Welcome back to Judge Jumbo's Jungle Pitch, where terrible startup ideas meet brutally honest math!",
                f"{jumbo_tokens} in {setting}",
                "zoom_in",
            ),
            (
                hook or "Today's founder bursts onto the stage waving a glowing mystery gadget and three espresso shots.",
                f"{founder_tokens} standing dramatically in {setting}",
                "pan_right",
            ),
            (
                "Wait until you hear the price tag, because this founder actually wants ten crore rupees today!",
                f"{founder_tokens} pointing excitedly at a glowing holographic chart",
                "zoom_out",
            ),
            (
                "Judge Jumbo adjusts his gold spectacles slowly, already regretting skipping his afternoon nap for this.",
                f"{jumbo_tokens} raising one skeptical eyebrow behind desk",
                "pan_left",
            ),
            (
                esc or "Then the founder admits the gadget needs three paid subscriptions before it even turns on.",
                f"{founder_tokens} sweating nervously while holding gadget",
                "zoom_in",
            ),
            (
                "Silence fills the jungle studio as Judge Jumbo writes one single number on his wooden clipboard.",
                f"{jumbo_tokens} writing calmly with tiny brass pen",
                "zoom_out",
            ),
            (
                twist or "Jumbo looks deadpan at the camera and offers two roasted peanuts for ninety percent equity.",
                f"{jumbo_tokens} deadpan close-up smiling slightly",
                "zoom_in",
            ),
        ]
        return [
            KidsScene(
                scene_id=idx,
                narration=narr,
                visual_prompt=f"{vis}, {art_style}",
                camera_motion=mot,  # type: ignore[arg-type]
            )
            for idx, (narr, vis, mot) in enumerate(rows, start=1)
        ]
