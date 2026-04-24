"""Deterministic rule-based compliance detection contracts."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class RuleFlags:
    """Rule-based compliance signal set."""

    critical: bool
    dnc: bool = False
    legal_threat: bool = False
    abuse: bool = False
    severe_hardship: bool = False
    matched_rules: list[str] = field(default_factory=list)


class RuleLayer:
    """Detects hard compliance triggers via deterministic rules."""

    def detect(self, text: str) -> RuleFlags:
        """Return rule-level compliance flags for the input message."""
        raise NotImplementedError

