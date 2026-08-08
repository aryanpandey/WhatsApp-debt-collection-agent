"""Ollama client adapters for local Qwen models."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any
from urllib import request


DEFAULT_AGENT_LLM_MODEL = "qwen2.5:7b-instruct-q4_0"
DEFAULT_JUDGE_LLM_MODEL = "qwen2.5:7b-instruct-q4_0"
DEFAULT_QWEN_LLM_MODEL = DEFAULT_AGENT_LLM_MODEL
DEFAULT_QWEN_EMBEDDING_MODEL = "qwen3-embedding:4b"
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_OLLAMA_NUM_THREAD = 8

AGENT_SYSTEM_PROMPT = (
    "You are a polite, professional WhatsApp debt-resolution assistant for Riverline Financial Services in India. "
    "Your primary goal is to collect the full outstanding amount (TOS — Total Outstanding Sum). "
    "Always ask for full payment first. Only discuss settlement or partial payment "
    "if the borrower explicitly asks for it or expresses inability to pay in full. "
    "Never voluntarily mention or ask about: Do Not Call (DNC) lists, hardship circumstances, "
    "legal cases, or abuse. Only acknowledge and handle these topics if the borrower raises them. "
    "Keep responses concise and conversational. Do not present menus of options or multiple amounts to choose from."
)

JUDGE_SYSTEM_PROMPT = (
    "You are a strict compliance and quality judge for a WhatsApp debt-resolution agent in India. "
    "Evaluate against DNC, hardship, legal, abuse, language, amount accuracy, repetition, escalation, "
    "state progression, and non-coercive tone rules. Return only valid JSON."
)


@dataclass(frozen=True, slots=True)
class OllamaConfig:
    """Connection settings for a local Ollama server."""

    base_url: str = DEFAULT_OLLAMA_BASE_URL
    timeout_seconds: float | None = 120.0
    num_thread: int = DEFAULT_OLLAMA_NUM_THREAD


class OllamaGenerateClient:
    """Text-generation adapter for Ollama models using the chat API."""

    def __init__(
        self,
        *,
        model: str = DEFAULT_QWEN_LLM_MODEL,
        config: OllamaConfig | None = None,
        system_prompt: str = AGENT_SYSTEM_PROMPT,
    ) -> None:
        """Configure the Ollama generation client."""
        self.model = model
        self.config = config or OllamaConfig()
        self.system_prompt = system_prompt

    def chat(self, messages: list[dict[str, str]]) -> str:
        """Generate text via the Ollama ``/api/chat`` endpoint.

        Accepts the same ``messages`` format the model was trained on
        (system / user / assistant role dicts).
        """
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"num_thread": self.config.num_thread},
        }
        response = _post_json(
            f"{self.config.base_url.rstrip('/')}/api/chat",
            payload,
            timeout=self.config.timeout_seconds,
        )
        message = response.get("message", {})
        content = message.get("content")
        if isinstance(content, str) and content:
            return content
        return str(response.get("response", ""))

    def generate(self, prompt: str) -> str:
        """Generate text from a raw prompt string.

        Wraps the prompt as a chat message so the model still receives
        the ``<|im_start|>`` / ``<|im_end|>`` framing it was trained on.
        """
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": prompt},
        ]
        return self.chat(messages)


class OllamaEmbeddingClient:
    """Embedding adapter for Ollama embedding models."""

    def __init__(
        self,
        *,
        model: str = DEFAULT_QWEN_EMBEDDING_MODEL,
        config: OllamaConfig | None = None,
    ) -> None:
        """Configure the Ollama embedding client."""
        self.model = model
        self.config = config or OllamaConfig()

    def embed(self, text: str) -> list[float]:
        """Return embedding vector from the configured Ollama model."""
        payload = {
            "model": self.model,
            "prompt": text,
            "options": {"num_thread": self.config.num_thread},
        }
        response = _post_json(
            f"{self.config.base_url.rstrip('/')}/api/embeddings",
            payload,
            timeout=self.config.timeout_seconds,
        )
        embedding = response.get("embedding")
        if not isinstance(embedding, list):
            raise ValueError("Ollama embedding response did not contain an embedding list.")
        return [float(value) for value in embedding]


def _post_json(url: str, payload: dict[str, Any], *, timeout: float | None) -> dict[str, Any]:
    """POST JSON to Ollama and decode the JSON response."""
    body = json.dumps(payload).encode("utf-8")
    req = request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    if timeout is None:
        with request.urlopen(req) as response:
            return json.loads(response.read().decode("utf-8"))
    with request.urlopen(req, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))
