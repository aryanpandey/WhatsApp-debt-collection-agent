"""Unit tests for probabilistic micro-state belief model."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from src.state.micro_states import BeliefDistribution, MicroStateBeliefUpdater, ProbabilisticMicroState


@pytest.fixture
def likelihood() -> ProbabilisticMicroState:
    """Create a representative likelihood belief for policy tests."""
    return ProbabilisticMicroState.from_likelihoods(
        atp={"can_pay_partial": 0.71, "cannot_pay": 0.14, "unknown": 0.07, "can_pay_full": 0.08},
        wtp={"willing": 0.62, "hesitant": 0.25, "refusing": 0.09, "unknown": 0.04},
        trust={"high": 0.20, "medium": 0.55, "low": 0.25},
        cooperation={"cooperative": 0.48, "evasive": 0.41, "hostile": 0.11},
        urgency={"high": 0.68, "medium": 0.29, "low": 0.03},
        phase={"discovery": 0.12, "alignment": 0.21, "negotiation": 0.57, "commitment": 0.10},
        updated_at=datetime(2026, 4, 24, tzinfo=UTC),
    )


def test_from_scores_normalizes_probabilities() -> None:
    belief = BeliefDistribution.from_scores(
        {"a": 2.0, "b": 1.0},
        ("a", "b"),
    )
    assert sum(belief.probabilities.values()) == pytest.approx(1.0)
    assert belief.probability("a") == pytest.approx(2.0 / 3.0)


def test_projection_requires_probability_and_margin() -> None:
    confident = BeliefDistribution.from_scores(
        {"can_pay_partial": 0.71, "cannot_pay": 0.14, "unknown": 0.07, "can_pay_full": 0.08},
        ("can_pay_full", "can_pay_partial", "cannot_pay", "unknown"),
    )
    projection = confident.project()
    assert projection.is_confident
    assert projection.label == "can_pay_partial"

    uncertain = BeliefDistribution.from_scores(
        {"willing": 0.50, "hesitant": 0.40, "refusing": 0.05, "unknown": 0.05},
        ("willing", "hesitant", "refusing", "unknown"),
    )
    projection = uncertain.project()
    assert not projection.is_confident
    assert projection.label == "unknown"


def test_policy_threshold_helpers_use_probabilities(likelihood: ProbabilisticMicroState) -> None:
    assert likelihood.settlement_ready()
    assert not likelihood.escalation_risk()
    assert not likelihood.empathy_needed()


def test_projection_returns_dimension_map(likelihood: ProbabilisticMicroState) -> None:
    projected = likelihood.projected_labels()
    assert projected["atp"].label == "can_pay_partial"
    assert projected["wtp"].label == "willing"
    assert projected["trust"].label == "medium"


def test_serialization_stores_full_belief_vector_and_meta(
    likelihood: ProbabilisticMicroState,
) -> None:
    payload = likelihood.as_probability_dict()
    assert "atp" in payload
    assert "trust" in payload
    assert "meta" in payload
    assert "entropy" in payload["meta"]
    assert "confidence" in payload["meta"]


def test_smoothing_uses_default_alpha(likelihood: ProbabilisticMicroState) -> None:
    prior = ProbabilisticMicroState.uniform(updated_at=datetime(2026, 4, 24, tzinfo=UTC))
    posterior = MicroStateBeliefUpdater(alpha=0.6).update(
        prior=prior,
        likelihood=likelihood,
        updated_at=datetime(2026, 4, 24, tzinfo=UTC),
    )
    expected = 0.6 * 0.25 + 0.4 * likelihood.probability("atp", "can_pay_partial")
    assert posterior.probability("atp", "can_pay_partial") == pytest.approx(expected)
    assert posterior.meta is not None
    assert posterior.meta.alpha == 0.6


def test_strong_signal_uses_lower_alpha() -> None:
    prior = ProbabilisticMicroState.uniform(updated_at=datetime(2026, 4, 24, tzinfo=UTC))
    likelihood = ProbabilisticMicroState.from_likelihoods(
        atp={"unknown": 1.0},
        wtp={"refusing": 0.95, "unknown": 0.05},
        trust={"low": 0.9, "medium": 0.1},
        cooperation={"hostile": 0.8, "evasive": 0.2},
        urgency={"high": 1.0},
        phase={"discovery": 1.0},
        updated_at=datetime(2026, 4, 24, tzinfo=UTC),
    )
    posterior = MicroStateBeliefUpdater(alpha=0.6, strong_signal_alpha=0.2).update(
        prior=prior,
        likelihood=likelihood,
        strong_signal=True,
        updated_at=datetime(2026, 4, 24, tzinfo=UTC),
    )
    assert posterior.probability("wtp", "refusing") >= 0.75
    assert posterior.escalation_risk()
    assert posterior.probability("cooperation", "hostile") >= 0.65
    assert posterior.trust_repair_needed()
    assert posterior.meta is not None
    assert posterior.meta.strong_signal
    assert posterior.meta.alpha == 0.2


def test_commitment_acceleration_uses_trust_and_willingness() -> None:
    state = ProbabilisticMicroState.from_likelihoods(
        atp={"can_pay_full": 0.6, "unknown": 0.4},
        wtp={"willing": 0.6, "unknown": 0.4},
        trust={"high": 0.7, "medium": 0.2, "low": 0.1},
        cooperation={"cooperative": 0.7, "evasive": 0.2, "hostile": 0.1},
        urgency={"medium": 1.0},
        phase={"commitment": 1.0},
    )
    assert state.commitment_acceleration_ready()

