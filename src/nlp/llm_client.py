"""LLM client boundary for local Ollama-backed generation."""

from __future__ import annotations

from typing import Protocol


class LLMClient(Protocol):
    """Text-generation interface used by agent components.

    Implementations must support both a raw ``generate`` shortcut and the
    structured ``chat`` method that mirrors the Ollama ``/api/chat``
    message format used during SFT training.
    """

    def generate(self, prompt: str) -> str:
        """Return generated text for a single-string prompt."""
        ...

    def chat(self, messages: list[dict[str, str]]) -> str:
        """Return generated text for a chat-style message list.

        Each element is ``{"role": "system"|"user"|"assistant", "content": ...}``.
        """
        ...
