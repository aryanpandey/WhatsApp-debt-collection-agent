"""Ollama client adapters for local Qwen models."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any
from urllib import request


DEFAULT_QWEN_LLM_MODEL = "qwen2.5:7b-instruct-q4_0"
DEFAULT_QWEN_EMBEDDING_MODEL = "qwen3-embedding:4b"
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"


@dataclass(frozen=True, slots=True)
class OllamaConfig:
    """Connection settings for a local Ollama server."""

    base_url: str = DEFAULT_OLLAMA_BASE_URL
    timeout_seconds: float = 120.0


class OllamaGenerateClient:
    """Text-generation adapter for Ollama models."""

    def __init__(
        self,
        *,
        model: str = DEFAULT_QWEN_LLM_MODEL,
        config: OllamaConfig | None = None,
    ) -> None:
        """Configure the Ollama generation client."""
        self.model = model
        self.config = config or OllamaConfig()

    def generate(self, prompt: str) -> str:
        """Generate text from the configured Ollama model."""
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
        }
        response = _post_json(
            f"{self.config.base_url.rstrip('/')}/api/generate",
            payload,
            timeout=self.config.timeout_seconds,
        )
        return str(response.get("response", ""))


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


def _post_json(url: str, payload: dict[str, Any], *, timeout: float) -> dict[str, Any]:
    """POST JSON to Ollama and decode the JSON response."""
    body = json.dumps(payload).encode("utf-8")
    req = request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with request.urlopen(req, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))
