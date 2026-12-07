"""Monetization compliance gate enforcing YouTube reused & inauthentic content rules."""

from __future__ import annotations

import re
from typing import Iterable, List

from .config import Settings
from .llm_client import LocalLLMClient, LocalLLMError
from .state import AgentState, ComplianceReport


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def jaccard_similarity(a: str, b: str) -> float:
    ta, tb = _tokenize(a), _tokenize(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / float(len(ta | tb))


class MonetizationComplianceGate:
    """Blocks raw/untransformed clippings or repetitive uploads from auto-scheduling."""

    def __init__(self, settings: Settings, llm: LocalLLMClient) -> None:
        self.settings = settings
        self.llm = llm

    def evaluate(
        self,
        state: AgentState,
        recent_titles: Iterable[str],
        candidate_title: str,
    ) -> ComplianceReport:
        reasons: List[str] = []
        warnings: List[str] = []
        score = 100

        # 1. Hard Shorts duration check
        if state.rendered_duration_sec <= 0:
            reasons.append("Rendered video duration is 0s or missing.")
            score -= 50
        elif state.rendered_duration_sec > self.settings.max_short_duration_sec:
            reasons.append(
                f"Duration {state.rendered_duration_sec:.1f}s exceeds Shorts cap "
                f"({self.settings.max_short_duration_sec:.1f}s)."
            )
            score -= 40

        # 2. Transformative value ratio check for clippings (sequential intro + outro sandwich)
        transformative_ratio = 1.0
        if state.source_kind == "clip":
            plan = state.transform_plan
            if not plan or not plan.commentary_script.strip():
                reasons.append("Clipping has no original commentary script (reused content risk).")
                transformative_ratio = 0.0
                score -= 50
            else:
                if not plan.intro_hook_speech.strip() or not plan.outro_commentary_speech.strip():
                    reasons.append(
                        "Clipping is missing intro_hook_speech or outro_commentary_speech."
                    )
                    score -= 40

                comm_dur = 0.0
                if plan.intro_duration_sec > 0 or plan.outro_duration_sec > 0:
                    comm_dur = plan.intro_duration_sec + plan.outro_duration_sec
                elif plan.commentary_duration_sec > 0:
                    comm_dur = plan.commentary_duration_sec

                if comm_dur > 0 and state.rendered_duration_sec > 0:
                    transformative_ratio = min(
                        1.0, comm_dur / state.rendered_duration_sec
                    )
                else:
                    # Estimate speaking duration (~2.5 words/sec) if audio wasn't synthesized
                    combined_speech = (
                        f"{plan.intro_hook_speech} {plan.outro_commentary_speech}".strip()
                        or plan.commentary_script
                    )
                    word_count = len(combined_speech.split())
                    est_sec = word_count / 2.5
                    transformative_ratio = (
                        min(1.0, est_sec / state.rendered_duration_sec)
                        if state.rendered_duration_sec > 0
                        else 0.0
                    )
                    warnings.append(
                        "Commentary WAV was not attached; transformative ratio estimated from script."
                    )
                if transformative_ratio < self.settings.min_clip_commentary_ratio:
                    reasons.append(
                        f"Transformative commentary ratio {transformative_ratio:.2f} is below "
                        f"minimum {self.settings.min_clip_commentary_ratio:.2f}."
                    )
                    score -= 35

            if not (state.source_attribution or (plan and plan.source_attribution)):
                warnings.append("No explicit source credit string provided for clipping.")
                score -= 5

        # 3. Anti-repetitious / inauthentic content similarity check against recent history
        max_sim = 0.0
        for prev in recent_titles:
            sim = jaccard_similarity(candidate_title, prev)
            if sim > max_sim:
                max_sim = sim
        if max_sim > self.settings.max_title_similarity:
            reasons.append(
                f"Title similarity ({max_sim:.2f}) too close to a recent upload "
                f"(cap {self.settings.max_title_similarity:.2f}; repetitious content risk)."
            )
            score -= 30

        # 4. Local LLM qualitative monetization & synthetic-media audit
        contains_synthetic = (
            state.transform_plan.contains_synthetic_media
            if state.transform_plan
            else self.settings.default_contains_synthetic_media
        )
        llm_audit = self._run_llm_audit(state, candidate_title)
        if llm_audit is not None:
            try:
                llm_score = int(llm_audit.get("originality_score", score))
            except (TypeError, ValueError):
                llm_score = score
            score = min(score, llm_score)
            if llm_audit.get("requires_synthetic_disclosure") is True:
                contains_synthetic = True
            raw_risks = llm_audit.get("policy_risks", [])
            if isinstance(raw_risks, str):
                raw_risks = [raw_risks] if raw_risks.strip() else []
            if isinstance(raw_risks, list):
                for issue in raw_risks:
                    if issue:
                        reasons.append(f"LLM audit: {issue}")

        score = max(0, min(100, score))
        passed = (len(reasons) == 0) and (score >= self.settings.min_compliance_score)

        return ComplianceReport(
            passed=passed,
            score=score,
            transformative_ratio=round(transformative_ratio, 3),
            max_history_similarity=round(max_sim, 3),
            contains_synthetic_media=contains_synthetic,
            reasons=reasons,
            warnings=warnings,
        )

    def _run_llm_audit(self, state: AgentState, candidate_title: str) -> dict | None:
        script = state.transform_plan.commentary_script if state.transform_plan else ""
        if not script and state.kids_plan:
            script = " ".join(s.narration for s in state.kids_plan.scenes)
        system_prompt = (
            "You are a strict YouTube Partner Program (YPP) monetization policy reviewer. "
            "Evaluate whether this Short complies with YouTube's Reused Content, Inauthentic Content "
            "(no mass-produced templates), and Altered/Synthetic Media disclosure rules. "
            "Return JSON with keys: originality_score (int 0-100), requires_synthetic_disclosure (bool), "
            "policy_risks (list of short strings, empty if safe)."
        )
        user_prompt = (
            f"Source kind: {state.source_kind}\n"
            f"Candidate title: {candidate_title}\n"
            f"Duration: {state.rendered_duration_sec:.1f}s\n"
            f"Original commentary script:\n{script[:1500]}"
        )
        try:
            return self.llm.chat_json(system_prompt, user_prompt, temperature=0.1)
        except LocalLLMError:
            return None

    def evaluate_kids_episode(
        self,
        state: AgentState,
        recent_titles: Iterable[str],
        candidate_title: str,
    ) -> ComplianceReport:
        """Enforces YouTube Kids & Family Quality Principles, COPPA, and anti-repetition rules."""
        state.made_for_kids = True
        reasons: List[str] = []
        warnings: List[str] = []
        score = 100

        # 1. Hard Shorts duration check
        if state.rendered_duration_sec <= 0:
            reasons.append("Rendered kids Short duration is 0s or missing.")
            score -= 50
        elif state.rendered_duration_sec > self.settings.max_short_duration_sec:
            reasons.append(
                f"Duration {state.rendered_duration_sec:.1f}s exceeds Shorts cap "
                f"({self.settings.max_short_duration_sec:.1f}s)."
            )
            score -= 40

        # 2. Educational / moral quality & storyboard completeness
        plan = state.kids_plan
        if not plan or len(plan.scenes) < 6:
            reasons.append("Kids episode lacks a complete 6+ scene storyboard.")
            score -= 45
        if not plan or not plan.learning_takeaway.strip():
            reasons.append("Kids episode is missing an educational or moral takeaway.")
            score -= 35

        full_script = " ".join(s.narration for s in plan.scenes) if plan else ""
        combined_text = f"{candidate_title} {full_script} {plan.learning_takeaway if plan else ''}".lower()

        unsafe_patterns = (
            r"\b(?:prank|horror|scary|nightmare|blood|weapon|kill|violent|creepy)\b",
            r"\b(?:buy now|promo code|sponsored|unboxing|merch|subscribe to win|giveaway)\b",
        )
        for pat in unsafe_patterns:
            match = re.search(pat, combined_text)
            if match:
                reasons.append(
                    f"Kids safety/commercial policy violation matched '{match.group(0)}'."
                )
                score -= 50

        # 3. Anti-repetitious / non-templated title check
        max_sim = 0.0
        for prev in recent_titles:
            sim = jaccard_similarity(candidate_title, prev)
            if sim > max_sim:
                max_sim = sim
        if max_sim > self.settings.max_title_similarity:
            reasons.append(
                f"Title similarity ({max_sim:.2f}) too close to a recent episode "
                f"(cap {self.settings.max_title_similarity:.2f}; templated content risk)."
            )
            score -= 30

        # 4. Local LLM Kids & Family Quality Principles audit
        contains_synthetic = self.settings.default_contains_synthetic_media
        llm_audit = self._run_kids_llm_audit(state, candidate_title, full_script)
        if llm_audit is not None:
            try:
                llm_score = int(llm_audit.get("originality_score", score))
            except (TypeError, ValueError):
                llm_score = score
            score = min(score, llm_score)
            if llm_audit.get("requires_synthetic_disclosure") is True:
                contains_synthetic = True
            raw_risks = llm_audit.get("policy_risks", [])
            if isinstance(raw_risks, str):
                raw_risks = [raw_risks] if raw_risks.strip() else []
            if isinstance(raw_risks, list):
                for issue in raw_risks:
                    if issue:
                        reasons.append(f"LLM kids audit: {issue}")

        score = max(0, min(100, score))
        passed = (len(reasons) == 0) and (score >= self.settings.min_compliance_score)

        return ComplianceReport(
            passed=passed,
            score=score,
            transformative_ratio=1.0,
            max_history_similarity=round(max_sim, 3),
            contains_synthetic_media=contains_synthetic,
            reasons=reasons,
            warnings=warnings,
        )

    def _run_kids_llm_audit(
        self,
        state: AgentState,
        candidate_title: str,
        full_script: str,
    ) -> dict | None:
        plan = state.kids_plan
        system_prompt = (
            "You are a YouTube Kids & Family Quality Principles + COPPA policy reviewer. "
            "Evaluate whether this Short (ages 5-9) is genuinely educational or morally enriching, "
            "age-appropriate, non-repetitive, and free of pranks, scary themes, or toy/commercial promotion. "
            "Return JSON with keys: originality_score (int 0-100), requires_synthetic_disclosure (bool), "
            "policy_risks (list of short strings, empty if safe)."
        )
        user_prompt = (
            f"Genre: {plan.genre if plan else 'unknown'}\n"
            f"Candidate title: {candidate_title}\n"
            f"Learning takeaway: {plan.learning_takeaway if plan else ''}\n"
            f"Duration: {state.rendered_duration_sec:.1f}s\n"
            f"Full narration:\n{full_script[:1500]}"
        )
        try:
            return self.llm.chat_json(system_prompt, user_prompt, temperature=0.1)
        except LocalLLMError:
            return None

    def evaluate_comedy_episode(
        self,
        state: AgentState,
        recent_titles: Iterable[str],
        candidate_title: str,
    ) -> ComplianceReport:
        """Validates original 3D comedy Shorts (general audience, non-repetitive, zero IP overlap)."""
        state.made_for_kids = False
        reasons: List[str] = []
        warnings: List[str] = []
        score = 100

        if state.rendered_duration_sec <= 0:
            reasons.append("Rendered comedy Short duration is 0s or missing.")
            score -= 50
        elif state.rendered_duration_sec > self.settings.max_short_duration_sec:
            reasons.append(
                f"Duration {state.rendered_duration_sec:.1f}s exceeds Shorts cap "
                f"({self.settings.max_short_duration_sec:.1f}s)."
            )
            score -= 40

        plan = state.kids_plan
        if not plan or len(plan.scenes) < 7:
            reasons.append("Comedy episode lacks a complete 7-8 scene 3-beat structure.")
            score -= 35

        full_script = " ".join(s.narration for s in plan.scenes) if plan else ""
        combined = f"{candidate_title} {full_script}".lower()
        for trope in ("sheru", "lion", "white suit", "gangster", "boli", "auction"):
            if re.search(rf"\b{re.escape(trope)}\b", combined):
                reasons.append(f"Originality guard triggered on forbidden trope '{trope}'.")
                score -= 45

        max_sim = 0.0
        for prev in recent_titles:
            sim = jaccard_similarity(candidate_title, prev)
            if sim > max_sim:
                max_sim = sim
        if max_sim > self.settings.max_title_similarity:
            reasons.append(
                f"Title similarity ({max_sim:.2f}) too close to a recent upload "
                f"(cap {self.settings.max_title_similarity:.2f}; repetitious content risk)."
            )
            score -= 30

        contains_synthetic = self.settings.default_contains_synthetic_media
        llm_audit = self._run_llm_audit(state, candidate_title)
        if llm_audit is not None:
            try:
                llm_score = int(llm_audit.get("originality_score", score))
            except (TypeError, ValueError):
                llm_score = score
            score = min(score, llm_score)
            if llm_audit.get("requires_synthetic_disclosure") is True:
                contains_synthetic = True
            raw_risks = llm_audit.get("policy_risks", [])
            if isinstance(raw_risks, str):
                raw_risks = [raw_risks] if raw_risks.strip() else []
            if isinstance(raw_risks, list):
                for issue in raw_risks:
                    if issue:
                        reasons.append(f"LLM audit: {issue}")

        score = max(0, min(100, score))
        passed = (len(reasons) == 0) and (score >= self.settings.min_compliance_score)
        return ComplianceReport(
            passed=passed,
            score=score,
            transformative_ratio=1.0,
            max_history_similarity=round(max_sim, 3),
            contains_synthetic_media=contains_synthetic,
            reasons=reasons,
            warnings=warnings,
        )
