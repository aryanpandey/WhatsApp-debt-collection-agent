"""Serialization helpers for SQLite-backed persistence stores."""

from __future__ import annotations

import json
from dataclasses import asdict, fields, is_dataclass
from datetime import datetime
from typing import Any

from src.domain.models import (
    ActionDecision,
    ClassificationResult,
    ComplianceDecision,
    ConversationTurn,
    MicroStateSnapshot,
    PolicyDecision,
)
from src.memory.models import AuditEvent, ExecutionTrace, ModelUpdate, TraceStep
from src.state.micro_states import (
    ATP_LABELS,
    COOPERATION_LABELS,
    PHASE_LABELS,
    TRUST_LABELS,
    URGENCY_LABELS,
    WTP_LABELS,
    BeliefDistribution,
    MicroStateMeta,
    ProbabilisticMicroState,
)


def dumps_json(payload: Any) -> str:
    """Serialize a JSON payload, including dataclasses and datetimes."""
    return json.dumps(payload, default=_json_default, sort_keys=True)


def loads_json(payload: str | None) -> Any:
    """Deserialize a JSON payload, returning None for null DB values."""
    if payload is None:
        return None
    return json.loads(payload)


def micro_state_to_json(micro_state: ProbabilisticMicroState | None) -> str | None:
    """Serialize a probabilistic micro-state to JSON."""
    if micro_state is None:
        return None
    return dumps_json(micro_state.as_probability_dict())


def micro_state_from_json(payload: str | None) -> ProbabilisticMicroState | None:
    """Deserialize a probabilistic micro-state from JSON."""
    data = loads_json(payload)
    if data is None:
        return None
    meta_data = data.get("meta") or {}
    updated_at = meta_data.get("updated_at")
    meta = MicroStateMeta(
        entropy=float(meta_data.get("entropy", 0.0)),
        confidence=float(meta_data.get("confidence", 1.0)),
        updated_at=datetime.fromisoformat(updated_at) if updated_at else datetime.now().astimezone(),
        alpha=float(meta_data.get("alpha") or 0.0),
        strong_signal=bool(meta_data.get("strong_signal", False)),
    )
    return ProbabilisticMicroState(
        atp=BeliefDistribution.from_scores(data.get("atp", {}), ATP_LABELS),
        wtp=BeliefDistribution.from_scores(data.get("wtp", {}), WTP_LABELS),
        trust=BeliefDistribution.from_scores(data.get("trust", {}), TRUST_LABELS),
        cooperation=BeliefDistribution.from_scores(data.get("cooperation", {}), COOPERATION_LABELS),
        urgency=BeliefDistribution.from_scores(data.get("urgency", {}), URGENCY_LABELS),
        phase=BeliefDistribution.from_scores(data.get("phase", {}), PHASE_LABELS),
        meta=meta,
    )


def turn_to_row_payload(turn: ConversationTurn) -> dict[str, Any]:
    """Convert a conversation turn into SQLite row payload fields."""
    return {
        "conversation_id": turn.conversation_id,
        "timestamp": turn.timestamp.isoformat(),
        "inbound_type": turn.inbound_type,
        "inbound_payload_json": dumps_json(turn.inbound_payload),
        "spec_state_before": turn.spec_state_before,
        "spec_state_after": turn.spec_state_after,
        "micro_state_json": _optional_dataclass_json(turn.micro_state),
        "classification_json": _optional_dataclass_json(turn.classification),
        "compliance_json": _optional_dataclass_json(turn.compliance),
        "policy_json": _optional_dataclass_json(turn.policy),
        "action_json": _optional_dataclass_json(turn.action),
        "outbound_message": turn.outbound_message,
    }


def turn_from_row(row: Any) -> ConversationTurn:
    """Convert a SQLite row into a conversation turn."""
    return ConversationTurn(
        conversation_id=row["conversation_id"],
        timestamp=datetime.fromisoformat(row["timestamp"]),
        inbound_type=row["inbound_type"],
        inbound_payload=loads_json(row["inbound_payload_json"]),
        spec_state_before=row["spec_state_before"],
        spec_state_after=row["spec_state_after"],
        micro_state=_optional_model(row["micro_state_json"], MicroStateSnapshot),
        classification=_optional_model(row["classification_json"], ClassificationResult),
        compliance=_optional_model(row["compliance_json"], ComplianceDecision),
        policy=_optional_model(row["policy_json"], PolicyDecision),
        action=_optional_model(row["action_json"], ActionDecision),
        outbound_message=row["outbound_message"],
    )


def audit_event_from_row(row: Any) -> AuditEvent:
    """Convert a SQLite row into an audit event."""
    return AuditEvent(
        event_id=row["event_id"],
        conversation_id=row["conversation_id"],
        event_type=row["event_type"],
        timestamp=datetime.fromisoformat(row["timestamp"]),
        payload=loads_json(row["payload_json"]),
    )


def trace_from_rows(trace_row: Any, step_rows: list[Any]) -> ExecutionTrace:
    """Convert SQLite trace rows into an execution trace."""
    return ExecutionTrace(
        trace_id=trace_row["trace_id"],
        conversation_id=trace_row["conversation_id"],
        turn=trace_row["turn_index"],
        started_at=datetime.fromisoformat(trace_row["started_at"]),
        completed_at=datetime.fromisoformat(trace_row["completed_at"]) if trace_row["completed_at"] else None,
        steps=[
            TraceStep(
                name=step["name"],
                timestamp=datetime.fromisoformat(step["timestamp"]),
                input_payload=loads_json(step["input_payload_json"]),
                output_payload=loads_json(step["output_payload_json"]),
            )
            for step in step_rows
        ],
    )


def model_update_from_row(row: Any) -> ModelUpdate:
    """Convert a SQLite row into a model update record."""
    return ModelUpdate(
        update_id=row["update_id"],
        component=row["component"],
        version=row["version"],
        timestamp=datetime.fromisoformat(row["timestamp"]),
        description=row["description"],
        metadata=loads_json(row["metadata_json"]),
    )


def _optional_dataclass_json(value: Any) -> str | None:
    """Serialize an optional dataclass as JSON."""
    if value is None:
        return None
    return dumps_json(asdict(value))


def _optional_model(payload: str | None, model_type: type) -> Any:
    """Deserialize an optional dataclass payload."""
    data = loads_json(payload)
    if data is None:
        return None
    if is_dataclass(model_type):
        allowed_fields = {field.name for field in fields(model_type)}
        data = {key: value for key, value in data.items() if key in allowed_fields}
    return model_type(**data)


def _json_default(value: Any) -> Any:
    """JSON serializer fallback for dataclasses and datetime values."""
    if isinstance(value, datetime):
        return value.isoformat()
    if hasattr(value, "__dataclass_fields__"):
        return asdict(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")
