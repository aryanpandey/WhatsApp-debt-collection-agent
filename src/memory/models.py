"""Persistence model types for audit, tracing, and model registry state."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


@dataclass(frozen=True, slots=True)
class AuditEvent:
    """Immutable audit event for a conversation-level decision or side effect."""

    event_id: str
    conversation_id: str
    event_type: str
    timestamp: datetime
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class TraceStep:
    """Single step inside a turn-level execution trace."""

    name: str
    timestamp: datetime
    input_payload: dict[str, Any] = field(default_factory=dict)
    output_payload: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ExecutionTrace:
    """Trace for one orchestrator cycle."""

    trace_id: str
    conversation_id: str
    turn: int
    started_at: datetime
    completed_at: datetime | None = None
    steps: list[TraceStep] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class ModelUpdate:
    """Logged model registry update."""

    update_id: str
    component: str
    version: str
    timestamp: datetime
    description: str
    metadata: dict[str, Any] = field(default_factory=dict)

