"""FastAPI application for localhost chat + observability."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from src.local_runtime.demo_profiles import DEFAULT_DEMO_CONVERSATION_ID
from src.local_runtime.models import (
    ChatRequest,
    ChatResponse,
    ConfirmPaymentRequest,
    ConfirmPaymentResponse,
    ResetRequest,
    ResetResponse,
)
from src.local_runtime.orchestrator_runtime import OrchestratorLocalRuntime


ROOT = Path(__file__).resolve().parent
STATIC_DIR = ROOT / "ui"

app = FastAPI(title="WhatsApp Debt Agent Localhost Runtime", version="0.1.0")
runtime = OrchestratorLocalRuntime()

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def index() -> FileResponse:
    """Serve local UI."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health() -> dict[str, str]:
    """Health endpoint for runtime checks."""
    return {"status": "ok"}


@app.get("/api/conversations")
def conversations() -> dict[str, list[str]]:
    """List available local conversations."""
    return {"conversations": runtime.list_conversations()}


@app.get("/api/conversations/history")
def conversations_history() -> dict[str, list[dict]]:
    """List all conversations with summary metadata for the sidebar."""
    return {"conversations": runtime.list_conversation_summaries()}


@app.get("/api/state")
def state(conversation_id: str = DEFAULT_DEMO_CONVERSATION_ID) -> dict:
    """Fetch full state snapshot for a conversation."""
    return runtime.snapshot(conversation_id)


@app.post("/api/chat", response_model=ChatResponse)
def chat(payload: ChatRequest) -> ChatResponse:
    """Send user message through the orchestrator pipeline."""
    clean_text = payload.message.strip()
    if not clean_text:
        raise HTTPException(status_code=400, detail="Message cannot be empty.")
    result = runtime.process_user_message(payload.conversation_id, clean_text)
    return ChatResponse(
        conversation_id=payload.conversation_id,
        reply=result["reply"],
        snapshot=result["snapshot"],
    )


@app.post("/api/confirm-payment", response_model=ConfirmPaymentResponse)
def confirm_payment(payload: ConfirmPaymentRequest) -> ConfirmPaymentResponse:
    """Operator-triggered payment confirmation."""
    snapshot = runtime.confirm_payment(payload.conversation_id)
    return ConfirmPaymentResponse(
        conversation_id=payload.conversation_id,
        confirmed=True,
        snapshot=snapshot,
    )


@app.post("/api/reset", response_model=ResetResponse)
def reset(payload: ResetRequest) -> ResetResponse:
    """Reset a conversation to initial state."""
    snapshot = runtime.reset_conversation(payload.conversation_id)
    return ResetResponse(
        conversation_id=payload.conversation_id,
        reset=True,
        snapshot=snapshot,
    )
