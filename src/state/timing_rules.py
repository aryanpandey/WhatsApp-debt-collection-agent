"""Timing guardrails for outbound behavior and dormancy."""

from __future__ import annotations

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo


IST = ZoneInfo("Asia/Kolkata")


class TimingGuard:
    """Applies quiet-hour, follow-up spacing, and dormancy timing rules."""

    QUIET_HOUR_START = 19
    QUIET_HOUR_END = 8
    MIN_FOLLOWUP_GAP = timedelta(hours=4)
    DORMANCY_THRESHOLD = timedelta(days=7)

    def is_quiet_hours(self, at: datetime) -> bool:
        """Return whether the provided timestamp falls within quiet hours (IST)."""
        at_ist = at.astimezone(IST)
        hour = at_ist.hour
        return hour >= self.QUIET_HOUR_START or hour < self.QUIET_HOUR_END

    def can_send_outbound(self, at: datetime, *, borrower_initiated_reply: bool) -> bool:
        """
        Check outbound message eligibility by quiet-hour policy.

        During quiet hours, outbound is allowed only as a reply to borrower-initiated
        conversation.
        """
        if not self.is_quiet_hours(at):
            return True
        return borrower_initiated_reply

    def respects_followup_spacing(
        self,
        *,
        now: datetime,
        last_agent_message_at: datetime | None,
        last_borrower_message_at: datetime | None,
    ) -> bool:
        """
        Validate minimum spacing for proactive follow-up messages.

        If borrower has replied after the last agent message, spacing is satisfied.
        Otherwise, a 4-hour minimum gap from last outbound message is required.
        """
        if last_agent_message_at is None:
            return True
        if last_borrower_message_at and last_borrower_message_at > last_agent_message_at:
            return True
        return now - last_agent_message_at >= self.MIN_FOLLOWUP_GAP

    def should_mark_dormant(self, *, now: datetime, last_borrower_message_at: datetime | None) -> bool:
        """Return whether conversation inactivity duration exceeds dormancy threshold."""
        if last_borrower_message_at is None:
            return False
        return now - last_borrower_message_at >= self.DORMANCY_THRESHOLD

