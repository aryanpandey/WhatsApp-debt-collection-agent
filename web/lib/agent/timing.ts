/**
 * Timing guardrails for outbound behavior and dormancy.
 *
 * 1:1 port of `src/state/timing_rules.py`:
 * - quiet hours 19:00–08:00 IST (outbound only as borrower-initiated reply)
 * - 4h minimum follow-up spacing (waived when the borrower replied since)
 * - 7-day dormancy threshold
 *
 * Plus `nextFollowUpTime`, the scheduling primitive used by the
 * `schedule_follow_up` tool. IST has no DST, so a fixed +05:30 offset is exact.
 */

const IST_OFFSET_MS = (5 * 60 + 30) * 60 * 1000;
const HOUR_MS = 60 * 60 * 1000;
const DAY_MS = 24 * HOUR_MS;

/** Interpret `at` as an IST wall clock returned as a UTC-shifted Date. */
function istWallClock(at: Date): Date {
  return new Date(at.getTime() + IST_OFFSET_MS);
}

function fromIstWallClock(wall: Date): Date {
  return new Date(wall.getTime() - IST_OFFSET_MS);
}

export class TimingGuard {
  readonly QUIET_HOUR_START = 19;
  readonly QUIET_HOUR_END = 8;
  readonly MIN_FOLLOWUP_GAP_MS = 4 * HOUR_MS;
  readonly DORMANCY_THRESHOLD_MS = 7 * DAY_MS;

  /** Hour of day (0–23) in Asia/Kolkata for the given instant. */
  istHour(at: Date): number {
    return istWallClock(at).getUTCHours();
  }

  /** Whether the timestamp falls within quiet hours (IST). */
  isQuietHours(at: Date): boolean {
    const hour = this.istHour(at);
    return hour >= this.QUIET_HOUR_START || hour < this.QUIET_HOUR_END;
  }

  /**
   * Outbound eligibility by quiet-hour policy: during quiet hours, outbound
   * is allowed only as a reply to a borrower-initiated conversation.
   */
  canSendOutbound(
    at: Date,
    options: { borrowerInitiatedReply: boolean },
  ): boolean {
    if (!this.isQuietHours(at)) return true;
    return options.borrowerInitiatedReply;
  }

  /**
   * Minimum spacing for proactive follow-ups: satisfied if the borrower
   * replied after the last agent message, else a 4h gap is required.
   */
  respectsFollowupSpacing(args: {
    now: Date;
    lastAgentMessageAt: Date | null;
    lastBorrowerMessageAt: Date | null;
  }): boolean {
    const { now, lastAgentMessageAt, lastBorrowerMessageAt } = args;
    if (lastAgentMessageAt === null) return true;
    if (lastBorrowerMessageAt && lastBorrowerMessageAt > lastAgentMessageAt) {
      return true;
    }
    return (
      now.getTime() - lastAgentMessageAt.getTime() >= this.MIN_FOLLOWUP_GAP_MS
    );
  }

  /** Whether conversation inactivity exceeds the 7-day dormancy threshold. */
  shouldMarkDormant(args: {
    now: Date;
    lastBorrowerMessageAt: Date | null;
  }): boolean {
    const { now, lastBorrowerMessageAt } = args;
    if (lastBorrowerMessageAt === null) return false;
    return (
      now.getTime() - lastBorrowerMessageAt.getTime() >=
      this.DORMANCY_THRESHOLD_MS
    );
  }

  /**
   * Earliest permissible time for a scheduled follow-up:
   * at or after `desiredAt` (default `now`), at least 4h after the last agent
   * message (unless the borrower replied since), and outside quiet hours
   * (shifted forward to 08:00 IST).
   */
  nextFollowUpTime(args: {
    now: Date;
    desiredAt?: Date | null;
    lastAgentMessageAt: Date | null;
    lastBorrowerMessageAt: Date | null;
  }): Date {
    const { now, desiredAt, lastAgentMessageAt, lastBorrowerMessageAt } = args;
    let candidate = desiredAt ?? now;

    if (
      lastAgentMessageAt &&
      !(lastBorrowerMessageAt && lastBorrowerMessageAt > lastAgentMessageAt)
    ) {
      const minSpacing = new Date(
        lastAgentMessageAt.getTime() + this.MIN_FOLLOWUP_GAP_MS,
      );
      if (candidate < minSpacing) candidate = minSpacing;
    }

    // Shift out of quiet hours to 08:00 IST.
    const wall = istWallClock(candidate);
    const hour = wall.getUTCHours();
    if (hour >= this.QUIET_HOUR_START) {
      wall.setUTCDate(wall.getUTCDate() + 1);
      wall.setUTCHours(this.QUIET_HOUR_END, 0, 0, 0);
      candidate = fromIstWallClock(wall);
    } else if (hour < this.QUIET_HOUR_END) {
      wall.setUTCHours(this.QUIET_HOUR_END, 0, 0, 0);
      candidate = fromIstWallClock(wall);
    }

    return candidate;
  }
}

export const timingGuard = new TimingGuard();
