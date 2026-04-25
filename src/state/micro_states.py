"""Probabilistic negotiation micro-state model."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import UTC, datetime


ATP_LABELS = ("can_pay_full", "can_pay_partial", "cannot_pay", "unknown")
WTP_LABELS = ("willing", "hesitant", "refusing", "unknown")
TRUST_LABELS = ("high", "medium", "low")
COOPERATION_LABELS = ("cooperative", "evasive", "hostile")
URGENCY_LABELS = ("high", "medium", "low")
PHASE_LABELS = ("discovery", "alignment", "negotiation", "commitment")
MICRO_STATE_DIMENSIONS = ("atp", "wtp", "trust", "cooperation", "urgency", "phase")


@dataclass(frozen=True, slots=True)
class ProjectedLabel:
    """Hard label derived from a probabilistic dimension for deterministic surfaces."""

    label: str
    probability: float
    margin: float
    is_confident: bool


@dataclass(frozen=True, slots=True)
class BeliefDistribution:
    """Normalized probability distribution over one micro-state dimension."""

    probabilities: dict[str, float]

    @classmethod
    def uniform(cls, labels: tuple[str, ...]) -> BeliefDistribution:
        """Create a uniform belief over the provided labels."""
        if not labels:
            raise ValueError("BeliefDistribution requires at least one label.")
        probability = 1.0 / len(labels)
        return cls({label: probability for label in labels})

    @classmethod
    def from_scores(cls, scores: dict[str, float], labels: tuple[str, ...]) -> BeliefDistribution:
        """Create a normalized belief distribution from raw model/rule scores."""
        if not labels:
            raise ValueError("BeliefDistribution requires at least one label.")
        normalized_scores = {label: max(float(scores.get(label, 0.0)), 0.0) for label in labels}
        total = sum(normalized_scores.values())
        if total <= 0.0:
            return cls.uniform(labels)
        return cls({label: value / total for label, value in normalized_scores.items()})

    def probability(self, label: str) -> float:
        """Return probability for a label, or 0 for labels outside the distribution."""
        return self.probabilities.get(label, 0.0)

    def entropy(self) -> float:
        """Return normalized entropy in [0, 1], where 1 means maximum uncertainty."""
        if len(self.probabilities) <= 1:
            return 0.0
        raw_entropy = -sum(
            probability * math.log(probability)
            for probability in self.probabilities.values()
            if probability > 0.0
        )
        return raw_entropy / math.log(len(self.probabilities))

    def project(
        self,
        *,
        min_probability: float = 0.55,
        min_margin: float = 0.15,
        unknown_label: str = "unknown",
    ) -> ProjectedLabel:
        """
        Project distribution to a hard label only when probability and margin are strong.

        If either threshold fails, return `unknown_label` with `is_confident=False`.
        """
        ranked = sorted(self.probabilities.items(), key=lambda item: item[1], reverse=True)
        top_label, top_probability = ranked[0]
        second_probability = ranked[1][1] if len(ranked) > 1 else 0.0
        margin = top_probability - second_probability
        is_confident = top_probability >= min_probability and margin >= min_margin
        return ProjectedLabel(
            label=top_label if is_confident else unknown_label,
            probability=top_probability,
            margin=margin,
            is_confident=is_confident,
        )

    def blend_with(
        self,
        likelihood: BeliefDistribution,
        *,
        alpha: float,
    ) -> BeliefDistribution:
        """Blend this prior with a likelihood distribution using alpha smoothing."""
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be between 0 and 1.")
        labels = tuple(self.probabilities.keys())
        scores = {
            label: alpha * self.probability(label) + (1.0 - alpha) * likelihood.probability(label)
            for label in labels
        }
        return BeliefDistribution.from_scores(scores, labels)


@dataclass(frozen=True, slots=True)
class MicroStateMeta:
    """Metadata attached to a full micro-state belief vector."""

    entropy: float
    confidence: float
    updated_at: datetime
    alpha: float
    strong_signal: bool = False


@dataclass(frozen=True, slots=True)
class ProbabilisticMicroState:
    """Belief-state representation of borrower negotiation posture."""

    atp: BeliefDistribution
    wtp: BeliefDistribution
    trust: BeliefDistribution
    cooperation: BeliefDistribution
    urgency: BeliefDistribution
    phase: BeliefDistribution
    meta: MicroStateMeta | None = None

    @classmethod
    def uniform(cls, *, updated_at: datetime | None = None) -> ProbabilisticMicroState:
        """Create a fully uniform micro-state belief."""
        state = cls(
            atp=BeliefDistribution.uniform(ATP_LABELS),
            wtp=BeliefDistribution.uniform(WTP_LABELS),
            trust=BeliefDistribution.uniform(TRUST_LABELS),
            cooperation=BeliefDistribution.uniform(COOPERATION_LABELS),
            urgency=BeliefDistribution.uniform(URGENCY_LABELS),
            phase=BeliefDistribution.uniform(PHASE_LABELS),
        )
        return state.with_meta(alpha=0.0, strong_signal=False, updated_at=updated_at)

    @classmethod
    def from_likelihoods(
        cls,
        *,
        atp: dict[str, float],
        wtp: dict[str, float],
        trust: dict[str, float],
        cooperation: dict[str, float],
        urgency: dict[str, float],
        phase: dict[str, float],
        updated_at: datetime | None = None,
    ) -> ProbabilisticMicroState:
        """Create a belief-state snapshot from LLM/rule likelihood scores."""
        state = cls(
            atp=BeliefDistribution.from_scores(atp, ATP_LABELS),
            wtp=BeliefDistribution.from_scores(wtp, WTP_LABELS),
            trust=BeliefDistribution.from_scores(trust, TRUST_LABELS),
            cooperation=BeliefDistribution.from_scores(cooperation, COOPERATION_LABELS),
            urgency=BeliefDistribution.from_scores(urgency, URGENCY_LABELS),
            phase=BeliefDistribution.from_scores(phase, PHASE_LABELS),
        )
        return state.with_meta(alpha=0.0, strong_signal=False, updated_at=updated_at)

    def probability(self, dimension: str, label: str) -> float:
        """Return a label probability for a named micro-state dimension."""
        return self.dimension(dimension).probability(label)

    def dimension(self, dimension: str) -> BeliefDistribution:
        """Return the belief distribution for a named dimension."""
        dimensions = {
            "atp": self.atp,
            "wtp": self.wtp,
            "trust": self.trust,
            "cooperation": self.cooperation,
            "urgency": self.urgency,
            "phase": self.phase,
        }
        try:
            return dimensions[dimension]
        except KeyError as exc:
            raise ValueError(f"Unknown micro-state dimension: {dimension}") from exc

    def projected_labels(
        self,
        *,
        min_probability: float = 0.55,
        min_margin: float = 0.15,
    ) -> dict[str, ProjectedLabel]:
        """Return projected hard labels for every dimension."""
        return {
            dimension: self.dimension(dimension).project(
                min_probability=min_probability,
                min_margin=min_margin,
            )
            for dimension in MICRO_STATE_DIMENSIONS
        }

    def with_meta(
        self,
        *,
        alpha: float,
        strong_signal: bool,
        updated_at: datetime | None = None,
    ) -> ProbabilisticMicroState:
        """Attach derived entropy/confidence metadata to a belief state."""
        entropy = self.mean_entropy()
        return ProbabilisticMicroState(
            atp=self.atp,
            wtp=self.wtp,
            trust=self.trust,
            cooperation=self.cooperation,
            urgency=self.urgency,
            phase=self.phase,
            meta=MicroStateMeta(
                entropy=entropy,
                confidence=1.0 - entropy,
                updated_at=updated_at or datetime.now(UTC),
                alpha=alpha,
                strong_signal=strong_signal,
            ),
        )

    def mean_entropy(self) -> float:
        """Return average normalized entropy across all belief dimensions."""
        distributions = tuple(self.dimension(dimension) for dimension in MICRO_STATE_DIMENSIONS)
        return sum(distribution.entropy() for distribution in distributions) / len(distributions)

    def as_probability_dict(self) -> dict[str, dict[str, float] | dict[str, float | str | bool | None]]:
        """Serialize the full belief vector for logging and evaluator input."""
        return {
            "atp": dict(self.atp.probabilities),
            "wtp": dict(self.wtp.probabilities),
            "trust": dict(self.trust.probabilities),
            "cooperation": dict(self.cooperation.probabilities),
            "urgency": dict(self.urgency.probabilities),
            "phase": dict(self.phase.probabilities),
            "meta": {
                "entropy": self.meta.entropy if self.meta else self.mean_entropy(),
                "confidence": self.meta.confidence if self.meta else 1.0 - self.mean_entropy(),
                "updated_at": self.meta.updated_at.isoformat() if self.meta else None,
                "alpha": self.meta.alpha if self.meta else None,
                "strong_signal": self.meta.strong_signal if self.meta else False,
            },
        }

    def settlement_ready(self) -> bool:
        """Policy helper for settlement strategy threshold."""
        return self.probability("atp", "can_pay_partial") >= 0.5 and self.probability("wtp", "willing") >= 0.4

    def escalation_risk(self) -> bool:
        """Policy helper for refusal/hostility threshold."""
        return self.probability("wtp", "refusing") >= 0.6 or self.probability("cooperation", "hostile") >= 0.5

    def empathy_needed(self) -> bool:
        """Policy helper for cannot-pay/hardship-like threshold."""
        return self.probability("atp", "cannot_pay") >= 0.45

    def trust_repair_needed(self) -> bool:
        """Policy helper for low-trust repair strategy."""
        return self.probability("trust", "low") >= 0.45

    def commitment_acceleration_ready(self) -> bool:
        """Policy helper for high-trust willing borrowers."""
        return self.probability("trust", "high") >= 0.5 and self.probability("wtp", "willing") >= 0.4


class MicroStateBeliefUpdater:
    """Applies turn-to-turn smoothing from prior belief and current likelihood."""

    def __init__(self, *, alpha: float = 0.6, strong_signal_alpha: float = 0.2) -> None:
        """Configure normal and strong-signal smoothing weights."""
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be between 0 and 1.")
        if not 0.0 <= strong_signal_alpha <= 1.0:
            raise ValueError("strong_signal_alpha must be between 0 and 1.")
        self.alpha = alpha
        self.strong_signal_alpha = strong_signal_alpha

    def update(
        self,
        *,
        prior: ProbabilisticMicroState | None,
        likelihood: ProbabilisticMicroState,
        strong_signal: bool = False,
        updated_at: datetime | None = None,
    ) -> ProbabilisticMicroState:
        """Return posterior belief from prior and likelihood distributions."""
        effective_alpha = self.strong_signal_alpha if strong_signal else self.alpha
        if prior is None:
            return likelihood.with_meta(
                alpha=0.0,
                strong_signal=strong_signal,
                updated_at=updated_at,
            )

        posterior = ProbabilisticMicroState(
            atp=prior.atp.blend_with(likelihood.atp, alpha=effective_alpha),
            wtp=prior.wtp.blend_with(likelihood.wtp, alpha=effective_alpha),
            trust=prior.trust.blend_with(likelihood.trust, alpha=effective_alpha),
            cooperation=prior.cooperation.blend_with(likelihood.cooperation, alpha=effective_alpha),
            urgency=prior.urgency.blend_with(likelihood.urgency, alpha=effective_alpha),
            phase=prior.phase.blend_with(likelihood.phase, alpha=effective_alpha),
        )
        return posterior.with_meta(
            alpha=effective_alpha,
            strong_signal=strong_signal,
            updated_at=updated_at,
        )

