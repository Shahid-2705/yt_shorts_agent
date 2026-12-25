"""OpenAI-compatible client for local Ollama or llama.cpp servers with 3-tier hardware tuning."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, Optional

import requests

from .config import Settings
from .hardware import build_optimization_plan, detect_hardware


class LocalLLMError(RuntimeError):
    """Raised when the local LLM endpoint fails or returns invalid JSON."""


class LocalLLMClient:
    """Talks to Ollama (/v1/chat/completions) or llama-server (/v1/chat/completions)."""

    def __init__(self, settings: Settings) -> None:
        self.base_url = settings.llm_base_url.rstrip("/")
        self.api_key = settings.llm_api_key
        self.model = settings.llm_model
        self.temperature = settings.llm_temperature
        self.hardware_profile = getattr(settings, "hardware_profile", "auto")

        # Adjust timeout automatically for CPU-only / iGPU systems unless explicitly raised
        snap = detect_hardware(override=self.hardware_profile)  # type: ignore[arg-type]
        plan = build_optimization_plan(snap)
        self.timeout_sec = max(settings.llm_timeout_sec, plan.llm_timeout_sec)
        self._runtime_options = {
            "num_ctx": plan.llm_num_ctx,
            "num_thread": plan.llm_num_thread,
            "num_gpu": plan.llm_num_gpu,
        }

    def health_check(self) -> bool:
        try:
            resp = requests.get(
                f"{self.base_url}/models",
                headers={"Authorization": f"Bearer {self.api_key}"},
                timeout=5,
            )
            return resp.status_code == 200
        except requests.RequestException:
            return False

    def unload_model(self) -> bool:
        """Evicts the active Ollama model from VRAM/RAM using keep_alive=0."""
        root = self.base_url[:-3] if self.base_url.endswith("/v1") else self.base_url
        try:
            resp = requests.post(
                f"{root}/api/generate",
                json={"model": self.model, "prompt": "", "stream": False, "keep_alive": 0},
                timeout=10,
            )
            return resp.status_code == 200
        except requests.RequestException:
            return False

    def unload_ollama(self) -> bool:
        """Alias for unload_model()."""
        return self.unload_model()

    def _post_chat(self, payload: Dict[str, Any]) -> requests.Response:
        return requests.post(
            f"{self.base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=self.timeout_sec,
        )

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: Optional[float] = None,
        json_mode: bool = False,
    ) -> str:
        payload: Dict[str, Any] = {
            "model": self.model,
            "temperature": self.temperature if temperature is None else temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "options": self._runtime_options,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        try:
            resp = self._post_chat(payload)
            # Older llama-server or strict OpenAI endpoints may reject response_format or options.
            if resp.status_code in (400, 422):
                payload.pop("options", None)
                if json_mode:
                    payload.pop("response_format", None)
                resp = self._post_chat(payload)
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"].strip()
        except Exception as exc:
            raise LocalLLMError(
                f"Local LLM call failed ({self.base_url}, model={self.model}): {exc}"
            ) from exc

    def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: Optional[float] = None,
    ) -> Dict[str, Any]:
        raw = self.chat(
            system_prompt=system_prompt + "\nReturn ONLY valid JSON with no markdown fences.",
            user_prompt=user_prompt,
            temperature=temperature,
            json_mode=True,
        )
        return self._extract_json(raw)

    @staticmethod
    def _extract_json(text: str) -> Dict[str, Any]:
        cleaned = text.strip()
        candidates = [cleaned]

        fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
        if fence:
            candidates.insert(0, fence.group(1).strip())

        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            candidates.append(cleaned[start : end + 1].strip())

        for cand in candidates:
            try:
                parsed = json.loads(cand)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                return parsed
            raise LocalLLMError(f"Expected JSON object, got {type(parsed).__name__}")

        raise LocalLLMError(f"Model did not return valid JSON: {text[:300]}")
