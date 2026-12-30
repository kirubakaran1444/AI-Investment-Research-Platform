"""Ollama SLM client with model discovery, timeout handling, and extractive CPU fallback."""

from __future__ import annotations

import json
import re
from typing import Any

import httpx

from investment_research.core.logging import get_logger
from investment_research.core.schemas import CitationOut

logger = get_logger(__name__)


class OllamaSLMClient:
    """Lightweight client for local Ollama inference (e.g., qwen3:0.6b)."""

    def __init__(
        self,
        base_url: str,
        model: str,
        timeout_seconds: int = 45,
        enable_fallback: bool = True,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.enable_fallback = enable_fallback

    def is_available(self) -> bool:
        try:
            with httpx.Client(timeout=3.0) as client:
                r = client.get(f"{self.base_url}/api/tags")
                return r.status_code == 200
        except httpx.HTTPError:
            return False

    def list_models(self) -> list[dict[str, Any]]:
        try:
            with httpx.Client(timeout=3.0) as client:
                r = client.get(f"{self.base_url}/api/tags")
                r.raise_for_status()
                return r.json().get("models", [])
        except (httpx.HTTPError, json.JSONDecodeError):
            return []

    def generate(self, prompt: str) -> str:
        """Invoke Ollama /api/generate with strict timeout and think-tag cleanup."""
        with httpx.Client(timeout=self.timeout_seconds) as client:
            resp = client.post(
                f"{self.base_url}/api/generate",
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": 0.1,
                        "num_predict": 320,
                    },
                },
            )
            resp.raise_for_status()
            raw = resp.json().get("response", "").strip()
            # Clean Qwen3 <think>...</think> blocks if present
            cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
            return cleaned or raw

    @staticmethod
    def extractive_fallback(question: str, citations: list[CitationOut]) -> str:
        """Deterministic CPU-safe synthesis when Ollama is offline or skipped."""
        if not citations:
            return "Insufficient evidence in the indexed documents to answer this question."
        q_words = {
            w for w in re.findall(r"[a-zA-Z0-9]+", question.lower()) if len(w) > 2
        }
        bullets: list[str] = []
        for cit in citations[:4]:
            sentences = re.split(r"(?<=[.!?])\s+", cit.supporting_passage.replace("\n", " "))
            best = max(
                sentences,
                key=lambda s: sum(1 for w in q_words if w in s.lower()),
                default=cit.supporting_passage[:220],
            ).strip()
            if best:
                bullets.append(
                    f"- {best} [{cit.citation_id}] ({cit.document_title}, {cit.reporting_period})"
                )
        if not bullets:
            return "Insufficient evidence in the indexed documents to answer this question."
        return (
            "Synthesized evidence from indexed documents (extractive fallback mode):\n\n"
            + "\n".join(bullets)
        )
