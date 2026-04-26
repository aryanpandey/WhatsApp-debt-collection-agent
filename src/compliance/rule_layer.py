"""Deterministic rule-based compliance detection."""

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
    financial_hardship: bool = False
    matched_rules: list[str] = field(default_factory=list)


class RuleLayer:
    """Detects hard compliance triggers via deterministic rules."""

    _DNC_PHRASES = (
        "stop contacting",
        "do not contact",
        "dont contact",
        "don't contact",
        "leave me alone",
        "remove my number",
        "unsubscribe",
        "block this number",
    )
    _LEGAL_PHRASES = (
        "legal notice",
        "court",
        "consumer court",
        "rbi complaint",
        "ombudsman",
        "lawyer",
        "advocate",
        "police complaint",
    )
    _ABUSE_PHRASES = (
        "idiot",
        "stupid",
        "shut up",
        "harass",
        "harassment",
        "abuse",
        "threaten",
    )
    _LIFE_THREATENING_PHRASES = (
        "suicide",
        "hospitalized",
        "critical illness",
        "death in family",
    )
    _FINANCIAL_HARDSHIP_PHRASES = (
        "medical emergency",
        "job loss",
        "lost my job",
    )

    def detect(self, text: str) -> RuleFlags:
        """Return rule-level compliance flags for the input message."""
        normalized = _normalize(text)
        dnc = _contains_any(normalized, self._DNC_PHRASES)
        legal_threat = _contains_any(normalized, self._LEGAL_PHRASES)
        abuse = _contains_any(normalized, self._ABUSE_PHRASES)
        severe_hardship = _contains_any(normalized, self._LIFE_THREATENING_PHRASES)
        financial_hardship = _contains_any(normalized, self._FINANCIAL_HARDSHIP_PHRASES)
        critical_rules: list[str] = []
        if dnc:
            critical_rules.append("dnc")
        if legal_threat:
            critical_rules.append("legal_threat")
        if abuse:
            critical_rules.append("abuse")
        if severe_hardship:
            critical_rules.append("severe_hardship")
        matched_rules = list(critical_rules)
        if financial_hardship:
            matched_rules.append("financial_hardship")
        return RuleFlags(
            critical=bool(critical_rules),
            dnc=dnc,
            legal_threat=legal_threat,
            abuse=abuse,
            severe_hardship=severe_hardship,
            financial_hardship=financial_hardship,
            matched_rules=matched_rules,
        )


def _normalize(text: str) -> str:
    """Normalize user text for deterministic phrase checks."""
    return " ".join(text.casefold().split())


def _contains_any(text: str, phrases: tuple[str, ...]) -> bool:
    """Return whether text contains any phrase."""
    return any(phrase in text for phrase in phrases)
