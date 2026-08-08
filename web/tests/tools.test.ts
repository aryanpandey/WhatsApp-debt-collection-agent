/**
 * Tool implementation tests against a temp (in-memory) SQLite DB:
 * settlement options respect floor/POS/TOS, the credit-score gate is
 * enforced, follow-up scheduling respects quiet hours / 4h / 7d, and the
 * per-state allowlist is enforced.
 */
import { beforeEach, describe, expect, it } from "vitest";
import { AmountValidationError } from "../lib/agent/amounts";
import {
  createToolExecutor,
  isToolAllowed,
  TOOL_DEFINITIONS,
  ToolNotAllowedError,
  toolsForState,
  UnknownToolError,
  type ToolExecutor,
} from "../lib/agent/tools/registry";
import type { ToolName } from "../lib/agent/types";
import { createDb, type Db, type Sqlite } from "../lib/db/client";
import { migrateDb } from "../lib/db/migrate";
import {
  getConversationState,
  markCreditScoreDisclosed,
  upsertBorrowerProfile,
} from "../lib/db/queries";
import { auditEvents, conversationTurns } from "../lib/db/schema";
import { DEMO_BORROWERS } from "../lib/db/seed-data";
import { eq } from "drizzle-orm";

// aryan-pandey: pos 84500, tos 103200, floor 62000, settlement 71800, dpd 118
const PROFILE = DEMO_BORROWERS[0];
const CID = PROFILE.conversationId;
const NOW = new Date("2026-01-05T06:00:00.000Z"); // 11:30 IST, not quiet

let db: Db;
let sqlite: Sqlite;
let executor: ToolExecutor;

function execute(state: Parameters<ToolExecutor["execute"]>[0], name: ToolName, args: Record<string, unknown> = {}) {
  return executor.execute(state, name, args, { conversationId: CID, now: NOW }) as Record<string, unknown>;
}

function insertTurn(turn: {
  turnIndex: number;
  timestamp: Date;
  inboundType: string;
  outboundMessage?: string | null;
}) {
  db.insert(conversationTurns)
    .values({
      conversationId: CID,
      turnIndex: turn.turnIndex,
      timestamp: turn.timestamp.toISOString(),
      inboundType: turn.inboundType,
      inboundPayloadJson: "{}",
      stateBefore: "negotiation",
      stateAfter: "negotiation",
      outboundMessage: turn.outboundMessage ?? null,
    })
    .run();
}

beforeEach(() => {
  ({ db, sqlite } = createDb(":memory:"));
  migrateDb(db);
  upsertBorrowerProfile(db, PROFILE);
  executor = createToolExecutor(db);
  return () => sqlite.close();
});

describe("get_customer_details", () => {
  it("returns POS, TOS, floor, DPD, due dates, loan id, settlement details", () => {
    const details = execute("intent_discovery", "get_customer_details") as any;
    expect(details.loan_id).toBe(PROFILE.loan.loanId);
    expect(details.pos).toBe(84500);
    expect(details.tos).toBe(103200);
    expect(details.settlement_floor).toBe(62000);
    expect(details.dpd).toBe(118);
    expect(details.original_due_date).toBe(PROFILE.loan.originalDueDate);
    expect(details.settlement_details.settlement_amount).toBe(71800);
    expect(details.settlement_details.plan_structures).toHaveLength(2);
  });
});

describe("calculate_settlement_options (floor ≤ POS ≤ TOS)", () => {
  it("rung 1 is the full POS", () => {
    const opt = execute("negotiation", "calculate_settlement_options", { ladder_rung: 1 }) as any;
    expect(opt.kind).toBe("full_payment");
    expect(opt.amount).toBe(84500);
  });

  it("rung 2 is the loan-record settlement amount within [floor, TOS]", () => {
    const opt = execute("negotiation", "calculate_settlement_options", { ladder_rung: 2 }) as any;
    expect(opt.kind).toBe("settlement_offer");
    expect(opt.amount).toBe(71800);
    expect(opt.amount).toBeGreaterThanOrEqual(62000);
    expect(opt.amount).toBeLessThanOrEqual(103200);
    expect(opt.savings_vs_pos).toBe(84500 - 71800);
  });

  it("rung 2 flags the credit-score disclosure exactly until acknowledged", () => {
    const before = execute("negotiation", "calculate_settlement_options", { ladder_rung: 2 }) as any;
    expect(before.credit_score_disclosure_required).toBe(true);
    markCreditScoreDisclosed(db, CID);
    const after = execute("negotiation", "calculate_settlement_options", { ladder_rung: 2 }) as any;
    expect(after.credit_score_disclosure_required).toBe(false);
  });

  it("rung 3 returns the permissible plan structures summing to POS", () => {
    const opt = execute("negotiation", "calculate_settlement_options", { ladder_rung: 3 }) as any;
    expect(opt.kind).toBe("structured_plans");
    expect(opt.plans).toHaveLength(2);
    for (const plan of opt.plans) {
      expect(plan.total).toBe(84500);
    }
  });

  it("rung 4 is the lowest permissible amount (the floor)", () => {
    const opt = execute("negotiation", "calculate_settlement_options", { ladder_rung: 4 }) as any;
    expect(opt.kind).toBe("final_best");
    expect(opt.amount).toBe(62000);
    expect(opt.savings_vs_pos).toBe(84500 - 62000);
  });

  it("rejects invalid rungs", () => {
    expect(() =>
      execute("negotiation", "calculate_settlement_options", { ladder_rung: 5 }),
    ).toThrow();
  });
});

describe("record_payment_commitment + credit-score gate", () => {
  const futureDate = "2026-01-07"; // NOW is 2026-01-05

  it("records a full-POS commitment without disclosure", () => {
    const result = execute("commitment", "record_payment_commitment", {
      amount: 84500,
      due_date: futureDate,
    }) as any;
    expect(result.status).toBe("pending");
  });

  it("refuses a settlement commitment before the disclosure is acknowledged", () => {
    expect(() =>
      execute("commitment", "record_payment_commitment", {
        amount: 71800,
        due_date: futureDate,
      }),
    ).toThrow(AmountValidationError);
  });

  it("records a settlement commitment after the disclosure is acknowledged", () => {
    markCreditScoreDisclosed(db, CID);
    const result = execute("commitment", "record_payment_commitment", {
      amount: 71800,
      due_date: futureDate,
    }) as any;
    expect(result.status).toBe("pending");
  });

  it("rejects amounts outside [floor, TOS] and past due dates", () => {
    expect(() =>
      execute("commitment", "record_payment_commitment", { amount: 50000, due_date: futureDate }),
    ).toThrow(AmountValidationError);
    expect(() =>
      execute("commitment", "record_payment_commitment", { amount: 84500, due_date: "2026-01-05" }),
    ).toThrow(AmountValidationError);
  });

  it("payment_received marks the commitment paid and closes paid_closed", () => {
    markCreditScoreDisclosed(db, CID);
    const result = execute("commitment", "record_payment_commitment", {
      amount: 84500,
      due_date: futureDate,
      payment_received: true,
    }) as any;
    expect(result.status).toBe("paid");
    expect(getConversationState(db, CID)?.disposition).toBe("paid_closed");
  });
});

describe("get_acceptable_due_date (risk/DPD-based window)", () => {
  it("dpd 118 yields a 14-day window starting tomorrow", () => {
    const window = execute("commitment", "get_acceptable_due_date") as any;
    expect(window.window_days).toBe(14);
    expect(window.earliest).toBe("2026-01-06");
    expect(window.latest).toBe("2026-01-19");
  });

  it("validates a proposed date and counters with the nearest acceptable one", () => {
    const inside = execute("commitment", "get_acceptable_due_date", {
      proposed_date: "2026-01-10",
    }) as any;
    expect(inside.acceptable).toBe(true);

    const beyond = execute("commitment", "get_acceptable_due_date", {
      proposed_date: "2026-02-01",
    }) as any;
    expect(beyond.acceptable).toBe(false);
    expect(beyond.nearest_acceptable).toBe("2026-01-19");
  });
});

describe("schedule_follow_up (quiet hours / 4h / 7d)", () => {
  it("schedules at the desired delay when permissible", () => {
    const result = execute("negotiation", "schedule_follow_up", {
      reason: " borrower went quiet",
      delay_hours: 6,
    }) as any;
    expect(result.scheduled_at).toBe("2026-01-05T12:00:00.000Z"); // +6h, 17:30 IST
    expect(result.conversation_dormant).toBe(false);
  });

  it("shifts quiet-hours follow-ups to 08:00 IST", () => {
    const quietNow = new Date("2026-01-05T15:00:00.000Z"); // 20:30 IST
    const result = executor.execute(
      "resolution",
      "schedule_follow_up",
      { reason: "dormant close" },
      { conversationId: CID, now: quietNow },
    ) as any;
    expect(result.scheduled_at).toBe("2026-01-06T02:30:00.000Z"); // 08:00 IST
  });

  it("enforces the 4h gap from the last agent message", () => {
    insertTurn({
      turnIndex: 1,
      timestamp: new Date(NOW.getTime() - 1 * 60 * 60 * 1000), // agent msg 1h ago
      inboundType: "system",
      outboundMessage: "last outbound",
    });
    const result = execute("negotiation", "schedule_follow_up", { reason: "nudge" }) as any;
    expect(result.scheduled_at).toBe("2026-01-05T09:00:00.000Z"); // last + 4h
  });

  it("waives the gap when the borrower replied after the last agent message", () => {
    insertTurn({
      turnIndex: 1,
      timestamp: new Date(NOW.getTime() - 2 * 60 * 60 * 1000),
      inboundType: "system",
      outboundMessage: "last outbound",
    });
    insertTurn({
      turnIndex: 2,
      timestamp: new Date(NOW.getTime() - 1 * 60 * 60 * 1000),
      inboundType: "borrower_message",
    });
    const result = execute("negotiation", "schedule_follow_up", { reason: "nudge" }) as any;
    expect(result.scheduled_at).toBe(NOW.toISOString());
  });

  it("flags the conversation dormant after 7 days of borrower silence", () => {
    insertTurn({
      turnIndex: 1,
      timestamp: new Date(NOW.getTime() - 8 * 24 * 60 * 60 * 1000),
      inboundType: "borrower_message",
    });
    const result = execute("resolution", "schedule_follow_up", { reason: "wake-up attempt" }) as any;
    expect(result.conversation_dormant).toBe(true);
  });
});

describe("escalate_to_human", () => {
  it("sets the escalated disposition with a reason code and audits it", () => {
    const result = execute("resolution", "escalate_to_human", {
      reason_code: "legal_threat",
      notes: "borrower mentioned a lawyer",
    }) as any;
    expect(result.escalated).toBe(true);
    const state = getConversationState(db, CID);
    expect(state?.disposition).toBe("escalated");
    expect(state?.escalationReason).toBe("legal_threat");
    const events = db.select().from(auditEvents).where(eq(auditEvents.conversationId, CID)).all();
    expect(events.some((e) => e.eventType === "escalated_to_human")).toBe(true);
  });

  it("rejects invalid reason codes", () => {
    expect(() =>
      execute("resolution", "escalate_to_human", { reason_code: "annoyed" }),
    ).toThrow();
  });
});

describe("per-state allowlist enforcement", () => {
  it("toolsForState returns exactly the allowlisted definitions", () => {
    expect(toolsForState("negotiation").map((t) => t.name)).toContain(
      "calculate_settlement_options",
    );
    expect(toolsForState("hardship_understanding").map((t) => t.name)).not.toContain(
      "calculate_settlement_options",
    );
    expect(toolsForState("resolution")).toHaveLength(3);
    expect(toolsForState("commitment").map((t) => t.name)).toContain(
      "record_payment_commitment",
    );
  });

  it("a state cannot call a non-allowlisted tool", () => {
    expect(isToolAllowed("hardship_understanding", "record_payment_commitment")).toBe(false);
    expect(() =>
      execute("hardship_understanding", "record_payment_commitment", {
        amount: 84500,
        due_date: "2026-01-07",
      }),
    ).toThrow(ToolNotAllowedError);
    expect(() =>
      execute("resolution", "calculate_settlement_options", { ladder_rung: 1 }),
    ).toThrow(ToolNotAllowedError);
  });

  it("unknown tools are rejected", () => {
    expect(() =>
      execute("negotiation", "delete_everything" as ToolName),
    ).toThrow(UnknownToolError);
  });

  it("all 7 tools have JSON-schema definitions", () => {
    expect(Object.keys(TOOL_DEFINITIONS)).toHaveLength(7);
  });
});
