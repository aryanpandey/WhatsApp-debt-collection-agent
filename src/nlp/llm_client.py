"""LLM client boundary for local Ollama-backed generation."""

from __future__ import annotations

from typing import Protocol


class LLMClient(Protocol):
    """Minimal text-generation interface used by agent components."""

    def generate(self, prompt: str) -> str:
        """Return generated text for a prompt."""
        ...
