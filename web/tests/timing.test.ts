/**
 * Timing guard tests — port of the TimingGuard coverage in
 * `tests/test_block1_deterministic_engine.py` (quiet hours, 4h spacing,
 * 7-day dormancy), plus nextFollowUpTime scheduling semantics.
 */
import { describe, expect, it } from "vitest";
import { TimingGuard } from "../lib/agent/timing";

const guard = new TimingGuard();
const utc = (iso: string) => new Date(`${iso}Z`);

describe("quiet hours (19:00–08:00 IST)", () => {
  it("20:00 IST is quiet; outbound only as borrower-initiated reply", () => {
    const quietTimeUtc = utc("2026-01-01T14:30:00"); // 20:00 IST
    expect(guard.isQuietHours(quietTimeUtc)).toBe(true);
    expect(
      guard.canSendOutbound(quietTimeUtc, { borrowerInitiatedReply: false }),
    ).toBe(false);
    expect(
      guard.canSendOutbound(quietTimeUtc, { borrowerInitiatedReply: true }),
    ).toBe(true);
  });

  it("boundaries: 19:00 IST quiet, 18:59 not; 08:00 IST not, 07:59 quiet", () => {
    expect(guard.isQuietHours(utc("2026-01-01T13:30:00"))).toBe(true); // 19:00 IST
    expect(guard.isQuietHours(utc("2026-01-01T13:29:00"))).toBe(false); // 18:59 IST
    expect(guard.isQuietHours(utc("2026-01-01T02:30:00"))).toBe(false); // 08:00 IST
    expect(guard.isQuietHours(utc("2026-01-01T02:29:00"))).toBe(true); // 07:59 IST
  });

  it("midday IST is not quiet and outbound is always allowed", () => {
    const midday = utc("2026-01-01T07:00:00"); // 12:30 IST
    expect(guard.isQuietHours(midday)).toBe(false);
    expect(guard.canSendOutbound(midday, { borrowerInitiatedReply: false })).toBe(true);
  });
});

describe("follow-up spacing (4h)", () => {
  it("requires a 4h gap from the last agent message", () => {
    const now = utc("2026-01-01T12:00:00");
    const lastAgent = new Date(now.getTime() - 2 * 60 * 60 * 1000);
    expect(
      guard.respectsFollowupSpacing({
        now,
        lastAgentMessageAt: lastAgent,
        lastBorrowerMessageAt: null,
      }),
    ).toBe(false);
  });

  it("is satisfied when the borrower replied after the last agent message", () => {
    const now = utc("2026-01-01T12:00:00");
    const lastAgent = new Date(now.getTime() - 2 * 60 * 60 * 1000);
    const lastBorrower = new Date(now.getTime() - 1 * 60 * 60 * 1000);
    expect(
      guard.respectsFollowupSpacing({
        now,
        lastAgentMessageAt: lastAgent,
        lastBorrowerMessageAt: lastBorrower,
      }),
    ).toBe(true);
  });

  it("is satisfied with no prior agent message", () => {
    expect(
      guard.respectsFollowupSpacing({
        now: utc("2026-01-01T12:00:00"),
        lastAgentMessageAt: null,
        lastBorrowerMessageAt: null,
      }),
    ).toBe(true);
  });
});

describe("dormancy (7 days)", () => {
  it("marks dormant after 7 days of borrower inactivity", () => {
    const now = utc("2026-01-10T00:00:00");
    const lastBorrower = new Date(now.getTime() - 8 * 24 * 60 * 60 * 1000);
    expect(guard.shouldMarkDormant({ now, lastBorrowerMessageAt: lastBorrower })).toBe(true);
  });

  it("does not mark dormant before the threshold or with no borrower message", () => {
    const now = utc("2026-01-10T00:00:00");
    const lastBorrower = new Date(now.getTime() - 6 * 24 * 60 * 60 * 1000);
    expect(guard.shouldMarkDormant({ now, lastBorrowerMessageAt: lastBorrower })).toBe(false);
    expect(guard.shouldMarkDormant({ now, lastBorrowerMessageAt: null })).toBe(false);
  });
});

describe("nextFollowUpTime", () => {
  it("shifts quiet-hours candidates to 08:00 IST", () => {
    const scheduled = guard.nextFollowUpTime({
      now: utc("2026-01-01T14:30:00"), // 20:00 IST
      lastAgentMessageAt: null,
      lastBorrowerMessageAt: null,
    });
    expect(scheduled.toISOString()).toBe("2026-01-02T02:30:00.000Z"); // 08:00 IST
    expect(guard.isQuietHours(scheduled)).toBe(false);
  });

  it("enforces the 4h gap from the last agent message", () => {
    const lastAgent = utc("2026-01-01T08:00:00"); // 13:30 IST
    const now = utc("2026-01-01T09:00:00"); // 14:30 IST
    const scheduled = guard.nextFollowUpTime({
      now,
      lastAgentMessageAt: lastAgent,
      lastBorrowerMessageAt: null,
    });
    expect(scheduled.toISOString()).toBe("2026-01-01T12:00:00.000Z"); // last + 4h
  });

  it("waives the 4h gap when the borrower replied since", () => {
    const now = utc("2026-01-01T09:00:00"); // 14:30 IST, not quiet
    const scheduled = guard.nextFollowUpTime({
      now,
      lastAgentMessageAt: utc("2026-01-01T08:30:00"),
      lastBorrowerMessageAt: utc("2026-01-01T08:45:00"),
    });
    expect(scheduled.toISOString()).toBe(now.toISOString());
  });

  it("honors a desired time when it is already permissible", () => {
    const now = utc("2026-01-01T06:00:00"); // 11:30 IST
    const desired = utc("2026-01-01T10:00:00"); // 15:30 IST
    const scheduled = guard.nextFollowUpTime({
      now,
      desiredAt: desired,
      lastAgentMessageAt: null,
      lastBorrowerMessageAt: null,
    });
    expect(scheduled.toISOString()).toBe(desired.toISOString());
  });
});
