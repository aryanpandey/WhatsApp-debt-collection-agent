"""Unit tests for Block 1 deterministic engine components."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import pytest

from src.actions.action_engine import ActionEngine
from src.actions.action_models import ActionType
from src.state.amount_rules import AmountValidationError, AmountValidator
from src.state.spec_states import (
    BorrowerClassification,
    ConfidenceLevel,
    SpecState,
    SpecStateMachine,
    SystemEventType,
)
from src.state.timing_rules import TimingGuard
from src.state.transition_rules import TransitionResolver


@pytest.fixture
def state_machine() -> SpecStateMachine:
    """Create a fresh spec state machine."""
    return SpecStateMachine()


@pytest.fixture
def transition_resolver() -> TransitionResolver:
    """Create a fresh transition resolver."""
    return TransitionResolver()


@pytest.fixture
def timing_guard() -> TimingGuard:
    """Create a fresh timing guard."""
    return TimingGuard()


@pytest.fixture
def amount_validator() -> AmountValidator:
    """Create a fresh amount validator."""
    return AmountValidator()


@pytest.fixture
def action_engine(amount_validator: AmountValidator) -> ActionEngine:
    """Create a fresh action engine."""
    return ActionEngine(amount_validator=amount_validator)


def test_initial_state_is_new(state_machine: SpecStateMachine) -> None:
    assert state_machine.get_initial_state() == SpecState.NEW


def test_progression_transition_allowed(state_machine: SpecStateMachine) -> None:
    assert state_machine.validate_transition(SpecState.NEW, SpecState.MESSAGE_RECEIVED)


def test_backward_transition_allowed_only_for_unclear_low(state_machine: SpecStateMachine) -> None:
    assert state_machine.validate_transition(
        SpecState.SETTLEMENT_EXPLAINED,
        SpecState.INTENT_ASKED,
        BorrowerClassification.UNCLEAR,
        ConfidenceLevel.LOW,
    )
    assert not state_machine.validate_transition(
        SpecState.SETTLEMENT_EXPLAINED,
        SpecState.INTENT_ASKED,
        BorrowerClassification.UNCLEAR,
        ConfidenceLevel.HIGH,
    )


def test_payment_received_style_transition_is_allowed(state_machine: SpecStateMachine) -> None:
    assert state_machine.validate_transition(SpecState.VERIFICATION, SpecState.PAYMENT_CONFIRMED)


def test_terminal_states_have_no_outgoing_transitions(state_machine: SpecStateMachine) -> None:
    assert not state_machine.validate_transition(SpecState.ESCALATED, SpecState.PAYMENT_CONFIRMED)
    assert not state_machine.validate_transition(SpecState.DORMANT, SpecState.INTENT_ASKED)


def test_refusal_escalates_from_any_progression_state(transition_resolver: TransitionResolver) -> None:
    target = transition_resolver.from_borrower_signal(
        SpecState.INTENT_ASKED,
        BorrowerClassification.REFUSES,
        ConfidenceLevel.HIGH,
    )
    assert target == SpecState.ESCALATED


def test_settlement_explained_can_backward_on_unclear_low(
    transition_resolver: TransitionResolver,
) -> None:
    target = transition_resolver.from_borrower_signal(
        SpecState.SETTLEMENT_EXPLAINED,
        BorrowerClassification.UNCLEAR,
        ConfidenceLevel.LOW,
    )
    assert target == SpecState.INTENT_ASKED


def test_clear_response_does_not_escalate(transition_resolver: TransitionResolver) -> None:
    target = transition_resolver.from_borrower_signal(
        SpecState.INTENT_ASKED,
        BorrowerClassification.CLEAR_RESPONSE,
        ConfidenceLevel.HIGH,
    )
    assert target == SpecState.INTENT_ASKED


def test_terminal_state_remains_terminal_on_borrower_signal(
    transition_resolver: TransitionResolver,
) -> None:
    target = transition_resolver.from_borrower_signal(
        SpecState.DORMANT,
        BorrowerClassification.REFUSES,
        ConfidenceLevel.HIGH,
    )
    assert target == SpecState.DORMANT


def test_system_event_mappings(transition_resolver: TransitionResolver) -> None:
    assert (
        transition_resolver.from_system_event(SpecState.AMOUNT_PENDING, SystemEventType.ZCM_RESPONSE)
        == SpecState.AMOUNT_SENT
    )
    assert (
        transition_resolver.from_system_event(SpecState.VERIFICATION, SystemEventType.PAYMENT_RECEIVED)
        == SpecState.PAYMENT_CONFIRMED
    )


def test_quiet_hours_and_borrower_initiated_reply(timing_guard: TimingGuard) -> None:
    quiet_time_utc = datetime(2026, 1, 1, 14, 30, tzinfo=UTC)  # 20:00 IST
    assert timing_guard.is_quiet_hours(quiet_time_utc)
    assert not timing_guard.can_send_outbound(quiet_time_utc, borrower_initiated_reply=False)
    assert timing_guard.can_send_outbound(quiet_time_utc, borrower_initiated_reply=True)


def test_followup_spacing(timing_guard: TimingGuard) -> None:
    now = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
    last_agent = now - timedelta(hours=2)
    assert not timing_guard.respects_followup_spacing(
        now=now,
        last_agent_message_at=last_agent,
        last_borrower_message_at=None,
    )
    assert timing_guard.respects_followup_spacing(
        now=now,
        last_agent_message_at=last_agent,
        last_borrower_message_at=now - timedelta(hours=1),
    )


def test_dormancy_threshold(timing_guard: TimingGuard) -> None:
    now = datetime(2026, 1, 10, 0, 0, tzinfo=UTC)
    last_borrower = now - timedelta(days=8)
    assert timing_guard.should_mark_dormant(now=now, last_borrower_message_at=last_borrower)


def test_amount_invariants(amount_validator: AmountValidator) -> None:
    amount_validator.validate_account_invariants(pos=50000, tos=65000, settlement_floor=30000)
    with pytest.raises(AmountValidationError):
        amount_validator.validate_account_invariants(pos=70000, tos=65000, settlement_floor=30000)
    with pytest.raises(AmountValidationError):
        amount_validator.validate_settlement_amount(
            settlement_amount=25000,
            settlement_floor=30000,
            tos=65000,
        )


def test_amount_validation_error_has_user_safe_message(amount_validator: AmountValidator) -> None:
    with pytest.raises(AmountValidationError) as exc:
        amount_validator.validate_account_invariants(pos=70000, tos=65000, settlement_floor=30000)
    assert "issue with your account details" in exc.value.user_safe_message.lower()


def test_action_mapping(action_engine: ActionEngine) -> None:
    action = action_engine.decide_action(
        conversation_id="c1",
        from_state=SpecState.SETTLEMENT_EXPLAINED,
        to_state=SpecState.AMOUNT_PENDING,
    )
    assert action is not None
    assert action.action_type == ActionType.REQUEST_SETTLEMENT_AMOUNT


def test_confirm_payment_requires_future_date(action_engine: ActionEngine) -> None:
    with pytest.raises(ValueError):
        action_engine.validate_action_transition(
            action_type=ActionType.CONFIRM_PAYMENT,
            from_state=SpecState.DATE_AMOUNT_ASKED,
            to_state=SpecState.PAYMENT_CONFIRMED,
            payment_date=date(2026, 1, 1),
            today=date(2026, 1, 1),
        )

    action_engine.validate_action_transition(
        action_type=ActionType.CONFIRM_PAYMENT,
        from_state=SpecState.DATE_AMOUNT_ASKED,
        to_state=SpecState.PAYMENT_CONFIRMED,
        payment_date=date(2026, 1, 2),
        today=date(2026, 1, 1),
    )

