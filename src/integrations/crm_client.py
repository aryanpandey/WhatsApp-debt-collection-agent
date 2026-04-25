"""CRM integration contracts for borrower and account metadata."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class BorrowerProfile:
    """Borrower profile and account context used by orchestrator."""

    borrower_id: str
    preferred_language: str | None
    zone: str | None
    dpd: int | None
    pos: float | None
    tos: float | None
    settlement_floor: float | None
    metadata: dict[str, Any] = field(default_factory=dict)


class CRMClient:
    """Loads and persists borrower/account state in CRM-backed storage."""

    def get_borrower_profile(self, borrower_id: str) -> BorrowerProfile:
        """Return borrower profile used to initialize conversation context."""
        raise NotImplementedError

    def upsert_conversation_metadata(
        self,
        conversation_id: str,
        metadata: dict[str, Any],
    ) -> None:
        """Persist derived metadata for reporting and traceability."""
        raise NotImplementedError

