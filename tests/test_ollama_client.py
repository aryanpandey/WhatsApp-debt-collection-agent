"""Unit tests for Ollama request payloads."""

from __future__ import annotations

import json
from urllib import request

from src.integrations.ollama_client import (
    AGENT_SYSTEM_PROMPT,
    DEFAULT_OLLAMA_NUM_THREAD,
    OllamaConfig,
    OllamaEmbeddingClient,
    OllamaGenerateClient,
)


def test_generate_client_uses_chat_endpoint(monkeypatch) -> None:
    captured = {}

    def fake_urlopen(req, timeout):
        captured["url"] = req.full_url
        captured["payload"] = json.loads(req.data.decode("utf-8"))
        captured["timeout"] = timeout
        return FakeResponse({"message": {"role": "assistant", "content": "ok"}})

    monkeypatch.setattr(request, "urlopen", fake_urlopen)

    client = OllamaGenerateClient(config=OllamaConfig(num_thread=8))
    assert client.generate("hello") == "ok"

    assert captured["url"].endswith("/api/chat")
    assert captured["payload"]["options"]["num_thread"] == DEFAULT_OLLAMA_NUM_THREAD
    messages = captured["payload"]["messages"]
    assert messages[0]["role"] == "system"
    assert messages[0]["content"] == AGENT_SYSTEM_PROMPT
    assert messages[1]["role"] == "user"
    assert messages[1]["content"] == "hello"


def test_chat_client_sends_messages_directly(monkeypatch) -> None:
    captured = {}

    def fake_urlopen(req, timeout):
        captured["url"] = req.full_url
        captured["payload"] = json.loads(req.data.decode("utf-8"))
        return FakeResponse({"message": {"role": "assistant", "content": "reply"}})

    monkeypatch.setattr(request, "urlopen", fake_urlopen)

    client = OllamaGenerateClient(config=OllamaConfig(num_thread=8))
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "msg"},
    ]
    assert client.chat(messages) == "reply"

    assert captured["url"].endswith("/api/chat")
    assert captured["payload"]["messages"] == messages


def test_embedding_client_sets_num_thread(monkeypatch) -> None:
    captured = {}

    def fake_urlopen(req, timeout):
        captured["payload"] = json.loads(req.data.decode("utf-8"))
        captured["timeout"] = timeout
        return FakeResponse({"embedding": [1, 2, 3]})

    monkeypatch.setattr(request, "urlopen", fake_urlopen)

    client = OllamaEmbeddingClient(config=OllamaConfig(num_thread=8))
    assert client.embed("hello") == [1.0, 2.0, 3.0]

    assert captured["payload"]["options"]["num_thread"] == DEFAULT_OLLAMA_NUM_THREAD


def test_generate_client_can_disable_timeout(monkeypatch) -> None:
    captured = {}

    def fake_urlopen(req, timeout=None):
        captured["timeout"] = timeout
        return FakeResponse({"message": {"role": "assistant", "content": "ok"}})

    monkeypatch.setattr(request, "urlopen", fake_urlopen)

    client = OllamaGenerateClient(config=OllamaConfig(timeout_seconds=None))
    assert client.generate("hello") == "ok"

    assert captured["timeout"] is None


class FakeResponse:
    """Context-manager response for urllib tests."""

    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def read(self) -> bytes:
        return json.dumps(self.payload).encode("utf-8")
