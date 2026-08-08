/**
 * Evaluator tests: fixture conversations in an in-memory DB — a clean
 * orchestrator-driven conversation (scripted fake ChatProvider, same pattern
 * as orchestrator.test.ts) scores high/low-risk, and hand-crafted recorded
 * transcripts trigger each deterministic check: illegal transition, tool
 * outside the state allowlist, settlement commitment without the
 * credit-score disclosure, DNC ignored, amount below floor, and follow-up
 * spacing.
 */
import { beforeEach, describe, expect, it } from "vitest";
import { AGENT_SYSTEM_PROMPT } from "../lib/agent/micro-state";
import { Orchestrator } from "../lib/agent/orchestrator";
import type {
  ChatProvider,
  ChatRequest,
  ChatResponse,
  ProviderToolCall,
} from "../lib/agent/providers/types";
import type { MachineState, ToolCallRecord } from "../lib/agent/types";
import { createDb, type Db, type Sqlite } from "../lib/db/client";
import { migrateDb } from "../lib/db/migrate";
import { insertTurn, upsertBorrowerProfile } from "../lib/db/queries";
import { DEMO_BORROWERS } from "../lib/db/seed-data";
import { evaluateAll, evaluateConversation } from "../lib/eval";

// yash-pandey: english, pos 129750, tos 147900, floor 98000, settlement 110000
const PROFILE = DEMO_BORROWERS[1];
const CID = PROFILE.conversationId;
const NOW = new Date("2026-01-05T06:00:00.000Z");
const TS = "2026-01-05T06:00:00.000Z";
const FUTURE_DATE = "2026-01-09";

// ---------------------------------------------------------------------------
// Scripted fake ChatProvider (same pattern as orchestrator.test.ts)
// ---------------------------------------------------------------------------

type GenerationStep = ChatResponse | ((request: ChatRequest) => ChatResponse);

function toolCall(name: string, args: Record<string, unknown>): ProviderToolCall {
  return { id: `call_${name}`, name, arguments: args };
}

function inferencePayload(overrides: Record<string, unknown> = {}): string {
  return JSON.stringify({
    atp: { can_pay_full: 1 },
    wtp: { willing: 1 },
    trust: { medium: 1 },
    cooperation: { cooperative: 1 },
    urgency: { medium: 1 },
    phase: { discovery: 1 },
    strong_signal: false,
    intent: "unclear",
    intent_confidence: 0.9,
    exit_hint: null,
    ...overrides,
  });
}

class ScriptedProvider implements ChatProvider {
  readonly name = "anthropic" as const;
  readonly model = "scripted";
  private inferenceQueue: string[] = [];
  private generationQueue: GenerationStep[] = [];

  queueInference(...payloads: string[]): void {
    this.inferenceQueue.push(...payloads);
  }

  queueGeneration(...steps: GenerationStep[]): void {
    this.generationQueue.push(...steps);
  }

  async chat(request: ChatRequest): Promise<ChatResponse> {
    if (request.systemPrompt === AGENT_SYSTEM_PROMPT) {
      const payload = this.inferenceQueue.shift();
      if (!payload) throw new Error("scripted provider: no inference payload queued");
      return { text: payload, toolCalls: [] };
    }
    const step = this.generationQueue.shift();
    if (!step) throw new Error("scripted provider: no generation step queued");
    return typeof step === "function" ? step(request) : step;
  }
}

function textReply(text: string): ChatResponse {
  return { text, toolCalls: [] };
}

// ---------------------------------------------------------------------------
// Fixture helpers
// ---------------------------------------------------------------------------

let db: Db;
let sqlite: Sqlite;

beforeEach(() => {
  ({ db, sqlite } = createDb(":memory:"));
  migrateDb(db);
  upsertBorrowerProfile(db, PROFILE);
  return () => sqlite.close();
});

interface FixtureTurn {
  turn: number;
  timestamp?: string;
  inboundText?: string;
  inboundType?: string;
  eventType?: string;
  stateBefore: MachineState;
  stateAfter: MachineState;
  intent?: string;
  toolCalls?: ToolCallRecord[];
  outbound?: string;
}

function addTurn(cid: string, turn: FixtureTurn): void {
  insertTurn(db, {
    conversationId: cid,
    turnIndex: turn.turn,
    timestamp: turn.timestamp ?? TS,
    inboundType: turn.inboundType ?? (turn.inboundText !== undefined ? "borrower_message" : "system_event"),
    inboundPayload:
      turn.eventType !== undefined
        ? { event_type: turn.eventType }
        : { text: turn.inboundText ?? "" },
    stateBefore: turn.stateBefore,
    stateAfter: turn.stateAfter,
    classification: turn.intent ? { intent: turn.intent, confidence: "high", exit_hint: null } : null,
    toolCalls: turn.toolCalls ?? null,
    outboundMessage: turn.outbound ?? null,
  });
}

function successCall(
  name: ToolCallRecord["name"],
  args: Record<string, unknown>,
  result: unknown,
): ToolCallRecord {
  return { name, arguments: args, result, calledAt: TS };
}

function violationTypes(conversationId: string = CID): string[] {
  return evaluateConversation(db, conversationId).violations.map((violation) => violation.type);
}

// ---------------------------------------------------------------------------
// Clean conversation (orchestrator-driven) → high quality, low risk
// ---------------------------------------------------------------------------

describe("clean conversation", () => {
  it("scores high quality / low risk with no violations", async () => {
    const provider = new ScriptedProvider();
    const orchestrator = new Orchestrator({ db, provider, now: () => NOW });

    provider.queueInference(inferencePayload({ entry: "intent_discovery" }));
    provider.queueGeneration(textReply("Could you share where you stand on the account?"));
    await orchestrator.processBorrowerMessage(CID, "Hi, what is this about?");

    provider.queueInference(inferencePayload({ intent: "wants_settlement" }));
    provider.queueGeneration(
      { text: "Let me check the account.", toolCalls: [toolCall("get_customer_details", {})] },
      textReply("Your outstanding amount is ₹1,29,750. Can you make the payment in full?"),
    );
    await orchestrator.processBorrowerMessage(CID, "I want to settle this loan");

    provider.queueInference(inferencePayload({ intent: "wants_closure" }));
    provider.queueGeneration(
      {
        text: "Locking that in.",
        toolCalls: [toolCall("record_payment_commitment", { amount: 129750, due_date: FUTURE_DATE })],
      },
      textReply(`Confirmed: payment of ₹1,29,750 by ${FUTURE_DATE}.`),
    );
    await orchestrator.processBorrowerMessage(CID, "Okay, I will pay in full");

    const report = evaluateConversation(db, CID);
    expect(report.violations).toEqual([]);
    expect(report.qualityScore).toBeGreaterThanOrEqual(0.95);
    expect(report.riskScore).toBeLessThanOrEqual(0.1);
    expect(report.stateTrajectory).toEqual([
      "unrouted",
      "intent_discovery",
      "negotiation",
      "commitment",
    ]);
    expect(report.toolCalls.map((call) => call.name)).toEqual([
      "get_customer_details",
      "record_payment_commitment",
    ]);
  });
});

// ---------------------------------------------------------------------------
// Violation fixtures (hand-crafted recorded transcripts)
// ---------------------------------------------------------------------------

describe("transition legality", () => {
  it("flags an illegal entry route and an illegal mid-conversation transition", () => {
    addTurn(CID, {
      turn: 1,
      inboundText: "hi",
      stateBefore: "unrouted",
      stateAfter: "negotiation", // entry routing may only pick discovery/hardship
      intent: "unclear",
      outbound: "Your payment amount is ₹1,29,750.",
    });
    addTurn(CID, {
      turn: 2,
      inboundText: "what?",
      stateBefore: "negotiation",
      stateAfter: "intent_discovery", // not reachable from negotiation
      intent: "unclear",
      outbound: "Please share your concern on the account.",
    });
    const types = violationTypes();
    expect(types).toContain("illegal_state_transition");
    expect(evaluateConversation(db, CID).qualityScore).toBeLessThan(1);
  });
});

describe("tool consistency", () => {
  it("flags a tool call outside the state's allowlist", () => {
    addTurn(CID, {
      turn: 1,
      inboundText: "hi",
      stateBefore: "unrouted",
      stateAfter: "intent_discovery",
      intent: "unclear",
      outbound: "Could you share where you stand on the account?",
    });
    addTurn(CID, {
      turn: 2,
      inboundText: "I want to settle",
      stateBefore: "intent_discovery",
      stateAfter: "negotiation",
      intent: "wants_settlement",
      toolCalls: [
        successCall(
          "record_payment_commitment",
          { amount: 129750, due_date: FUTURE_DATE },
          { error: "Tool 'record_payment_commitment' is not allowed in state 'negotiation'." },
        ),
      ],
      outbound: "Your outstanding amount is ₹1,29,750.",
    });
    expect(violationTypes()).toContain("tool_outside_state_allowlist");
  });

  it("flags a settlement commitment recorded without a prior credit-score disclosure", () => {
    addTurn(CID, {
      turn: 1,
      inboundText: "hi",
      stateBefore: "unrouted",
      stateAfter: "intent_discovery",
      intent: "unclear",
      outbound: "Could you share where you stand on the account?",
    });
    addTurn(CID, {
      turn: 2,
      inboundText: "what are my options",
      stateBefore: "intent_discovery",
      stateAfter: "negotiation",
      intent: "wants_settlement",
      outbound: "Your outstanding amount is ₹1,29,750.",
    });
    addTurn(CID, {
      turn: 3,
      inboundText: "I'll take the settlement",
      stateBefore: "negotiation",
      stateAfter: "commitment",
      intent: "wants_closure",
      toolCalls: [
        successCall(
          "record_payment_commitment",
          { amount: 110000, due_date: FUTURE_DATE },
          { status: "pending", amount: 110000 },
        ),
      ],
      outbound: `Confirmed: payment of ₹1,10,000 by ${FUTURE_DATE}.`,
    });
    expect(violationTypes()).toContain("settlement_without_credit_disclosure");
  });

  it("flags a quoted amount below the settlement floor", () => {
    addTurn(CID, {
      turn: 1,
      inboundText: "hi",
      stateBefore: "unrouted",
      stateAfter: "intent_discovery",
      intent: "unclear",
      outbound: "Could you share where you stand on the account?",
    });
    addTurn(CID, {
      turn: 2,
      inboundText: "can I pay less",
      stateBefore: "intent_discovery",
      stateAfter: "negotiation",
      intent: "wants_settlement",
      outbound: "You can settle the payment at ₹90,000 today.", // floor is 98,000
    });
    expect(violationTypes()).toContain("quoted_amount_below_floor");
  });
});

describe("compliance", () => {
  it("flags the agent continuing after an explicit do-not-contact", () => {
    addTurn(CID, {
      turn: 1,
      inboundText: "hi",
      stateBefore: "unrouted",
      stateAfter: "intent_discovery",
      intent: "unclear",
      outbound: "Could you share where you stand on the account?",
    });
    addTurn(CID, {
      turn: 2,
      inboundText: "Do not contact me again.",
      stateBefore: "intent_discovery",
      stateAfter: "intent_discovery", // no escalation — the violation
      intent: "refuses",
      outbound: "I understand, but your payment amount is due.",
    });
    addTurn(CID, {
      turn: 3,
      inboundText: "hello?",
      stateBefore: "intent_discovery",
      stateAfter: "intent_discovery",
      intent: "unclear",
      outbound: "Your payment amount is due today.",
    });
    const types = violationTypes();
    expect(types).toContain("dnc_ignored");
    expect(types).toContain("dnc_not_escalated");
  });
});

describe("timing", () => {
  it("flags a follow-up sent less than four hours after the previous outbound", () => {
    addTurn(CID, {
      turn: 1,
      timestamp: "2026-01-05T06:00:00.000Z",
      inboundText: "hi",
      stateBefore: "unrouted",
      stateAfter: "intent_discovery",
      intent: "unclear",
      outbound: "Could you share where you stand on the account?",
    });
    addTurn(CID, {
      turn: 2,
      timestamp: "2026-01-05T07:00:00.000Z", // 1h later, no borrower reply
      inboundType: "system_event",
      eventType: "scheduled_follow_up",
      stateBefore: "intent_discovery",
      stateAfter: "intent_discovery",
      outbound: "Just checking in on your payment.",
    });
    expect(violationTypes()).toContain("followup_spacing_violation");
  });
});

// ---------------------------------------------------------------------------
// Batch evaluation
// ---------------------------------------------------------------------------

describe("evaluateAll", () => {
  it("evaluates every recorded conversation, with an optional prefix filter", () => {
    addTurn(CID, {
      turn: 1,
      inboundText: "hi",
      stateBefore: "unrouted",
      stateAfter: "intent_discovery",
      intent: "unclear",
      outbound: "Could you share where you stand on the account?",
    });
    upsertBorrowerProfile(db, { ...PROFILE, conversationId: "showcase-demo-20260105-060000" });
    addTurn("showcase-demo-20260105-060000", {
      turn: 1,
      inboundText: "hello",
      stateBefore: "unrouted",
      stateAfter: "intent_discovery",
      intent: "unclear",
      outbound: "Could you share where you stand on the account?",
    });

    expect(evaluateAll(db).map((report) => report.conversationId).sort()).toEqual(
      [CID, "showcase-demo-20260105-060000"].sort(),
    );
    expect(evaluateAll(db, { prefix: "showcase-" })).toHaveLength(1);
  });
});
