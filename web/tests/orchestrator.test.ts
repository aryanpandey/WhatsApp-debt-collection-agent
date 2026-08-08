/**
 * Orchestrator tests: the full per-turn loop against a scripted fake
 * ChatProvider — cooperative flow through discovery → negotiation →
 * commitment, hardship entry routing, exit-hint escalation mid-ladder,
 * credit-score gate enforcement, per-state tool allowlists, terminal
 * short-circuit, agent-draft compliance regeneration, and system events.
 */
import { beforeEach, describe, expect, it } from "vitest";
import { eq } from "drizzle-orm";
import { AGENT_SYSTEM_PROMPT } from "../lib/agent/micro-state";
import {
  CREDIT_SCORE_DISCLOSURE,
  ESCALATED_CANNED_RESPONSE,
  HANDOFF_MESSAGES,
  Orchestrator,
  SAFE_FALLBACK_RESPONSE,
} from "../lib/agent/orchestrator";
import type {
  ChatProvider,
  ChatRequest,
  ChatResponse,
  ProviderToolCall,
} from "../lib/agent/providers/types";
import { getStateDefinition } from "../lib/agent/states";
import { createDb, type Db, type Sqlite } from "../lib/db/client";
import { migrateDb } from "../lib/db/migrate";
import {
  getConversationState,
  markCreditScoreDisclosed,
  upsertBorrowerProfile,
} from "../lib/db/queries";
import { auditEvents, conversationTurns, paymentCommitments } from "../lib/db/schema";
import { DEMO_BORROWERS } from "../lib/db/seed-data";

// aryan-pandey: pos 84500, tos 103200, floor 62000, settlement 71800, dpd 118
const PROFILE = DEMO_BORROWERS[0];
const CID = PROFILE.conversationId;
const NOW = new Date("2026-01-05T06:00:00.000Z");
const FUTURE_DATE = "2026-01-07";

// ---------------------------------------------------------------------------
// Scripted fake ChatProvider
// ---------------------------------------------------------------------------

type GenerationStep = ChatResponse | ((request: ChatRequest) => ChatResponse);

function toolCall(name: string, args: Record<string, unknown>): ProviderToolCall {
  return { id: `call_${name}`, name, arguments: args };
}

function inferencePayload(overrides: Record<string, unknown> = {}): string {
  return JSON.stringify({
    atp: { can_pay_partial: 0.6, can_pay_full: 0.4 },
    wtp: { willing: 0.7, hesitant: 0.3 },
    trust: { medium: 1 },
    cooperation: { cooperative: 1 },
    urgency: { medium: 1 },
    phase: { discovery: 1 },
    strong_signal: false,
    intent: "unclear",
    intent_confidence: 0.8,
    exit_hint: null,
    ...overrides,
  });
}

class ScriptedProvider implements ChatProvider {
  readonly name = "anthropic" as const;
  readonly model = "scripted";
  readonly requests: ChatRequest[] = [];
  private inferenceQueue: string[] = [];
  private generationQueue: GenerationStep[] = [];

  queueInference(...payloads: string[]): void {
    this.inferenceQueue.push(...payloads);
  }

  queueGeneration(...steps: GenerationStep[]): void {
    this.generationQueue.push(...steps);
  }

  async chat(request: ChatRequest): Promise<ChatResponse> {
    this.requests.push(request);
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
// Setup
// ---------------------------------------------------------------------------

let db: Db;
let sqlite: Sqlite;
let provider: ScriptedProvider;
let orchestrator: Orchestrator;

beforeEach(() => {
  ({ db, sqlite } = createDb(":memory:"));
  migrateDb(db);
  upsertBorrowerProfile(db, PROFILE);
  provider = new ScriptedProvider();
  orchestrator = new Orchestrator({ db, provider, now: () => NOW });
  return () => sqlite.close();
});

function turns(conversationId = CID) {
  return db
    .select()
    .from(conversationTurns)
    .where(eq(conversationTurns.conversationId, conversationId))
    .all();
}

// ---------------------------------------------------------------------------
// Cooperative flow: discovery → negotiation → commitment
// ---------------------------------------------------------------------------

describe("cooperative flow", () => {
  it("walks discovery → negotiation → commitment with tool calls recorded", async () => {
    // Turn 1: entry routing into intent_discovery.
    provider.queueInference(
      inferencePayload({ entry: "intent_discovery", entry_rationale: "No hardship signal." }),
    );
    provider.queueGeneration(textReply("Could you share where you stand on the account?"));
    const t1 = await orchestrator.processBorrowerMessage(CID, "Hi, what is this about?");
    expect(t1.state).toBe("intent_discovery");
    expect(t1.disposition).toBeNull();
    expect(t1.reply).toContain("where you stand");
    // Only the intent_discovery allowlist was offered to the provider.
    const genRequest = provider.requests.at(-1)!;
    expect(genRequest.tools!.map((tool) => tool.name)).toEqual(
      getStateDefinition("intent_discovery").tools,
    );

    // Turn 2: willingness → negotiation (ladder rung 1), with a tool call.
    provider.queueInference(inferencePayload({ intent: "wants_settlement" }));
    provider.queueGeneration(
      { text: "Let me pull up the account.", toolCalls: [toolCall("get_customer_details", {})] },
      textReply("Your outstanding balance is ₹84,500. Can you pay this in full?"),
    );
    const t2 = await orchestrator.processBorrowerMessage(CID, "I want to settle this loan");
    expect(t2.state).toBe("negotiation");
    expect(t2.toolCalls.map((call) => call.name)).toEqual(["get_customer_details"]);
    expect(t2.toolCalls[0].result).toMatchObject({ pos: 84500 });
    expect(getConversationState(db, CID)?.ladder).toEqual({
      ladderKey: "negotiation_ladder",
      rung: 1,
      loopsAtRung: 0,
    });
    // Negotiation's allowlist — and nothing else — was offered.
    const negRequest = provider.requests.find((request) =>
      request.systemPrompt.includes("Current state: negotiation"),
    )!;
    expect(negRequest.tools!.map((tool) => tool.name)).toEqual(
      getStateDefinition("negotiation").tools,
    );

    // Turn 3: acceptance → commitment; the commitment tool records it.
    provider.queueInference(inferencePayload({ intent: "wants_closure" }));
    provider.queueGeneration(
      {
        text: "Locking that in.",
        toolCalls: [
          toolCall("record_payment_commitment", { amount: 84500, due_date: FUTURE_DATE }),
        ],
      },
      textReply("Confirmed: ₹84,500 by 2026-01-07."),
    );
    const t3 = await orchestrator.processBorrowerMessage(CID, "Okay, I will pay in full");
    expect(t3.state).toBe("commitment");
    expect(t3.toolCalls[0].result).toMatchObject({ status: "pending", amount: 84500 });
    const commitments = db
      .select()
      .from(paymentCommitments)
      .where(eq(paymentCommitments.conversationId, CID))
      .all();
    expect(commitments).toHaveLength(1);
    expect(commitments[0]).toMatchObject({ amount: 84500, dueDate: FUTURE_DATE, status: "pending" });

    // Every turn was persisted with classification + tool-call records.
    expect(turns()).toHaveLength(3);
    const lastTurn = turns()[2];
    expect(JSON.parse(lastTurn.classificationJson!)).toMatchObject({ intent: "wants_closure" });
    expect(JSON.parse(lastTurn.toolCallsJson!)).toHaveLength(1);
    expect(lastTurn.stateBefore).toBe("negotiation");
    expect(lastTurn.stateAfter).toBe("commitment");

    // Audit events cover classification + transitions.
    const events = db.select().from(auditEvents).where(eq(auditEvents.conversationId, CID)).all();
    expect(events.filter((event) => event.eventType === "classification")).toHaveLength(3);
    expect(events.some((event) => event.eventType === "state_transition")).toBe(true);
  });
});

// ---------------------------------------------------------------------------
// Entry routing
// ---------------------------------------------------------------------------

describe("entry routing", () => {
  it("routes a hardship first message into hardship_understanding", async () => {
    provider.queueInference(
      inferencePayload({
        intent: "hardship",
        entry: "hardship_understanding",
        entry_rationale: "Borrower mentions job loss.",
      }),
    );
    provider.queueGeneration(textReply("I'm really sorry to hear that. How long has it been?"));
    const result = await orchestrator.processBorrowerMessage(CID, "Things have been hard lately");
    expect(result.state).toBe("hardship_understanding");
    const turn = turns()[0];
    expect(JSON.parse(turn.classificationJson!)).toMatchObject({
      intent: "hardship",
      entry: "hardship_understanding",
    });
  });
});

// ---------------------------------------------------------------------------
// Exit hints and compliance escalation
// ---------------------------------------------------------------------------

describe("exit hints + compliance escalation", () => {
  async function reachNegotiation() {
    provider.queueInference(inferencePayload({ entry: "intent_discovery" }));
    provider.queueGeneration(textReply("How can we help?"));
    await orchestrator.processBorrowerMessage(CID, "hello");
    provider.queueInference(inferencePayload({ intent: "wants_settlement" }));
    provider.queueGeneration(textReply("Your balance is ₹84,500."));
    await orchestrator.processBorrowerMessage(CID, "I might settle");
  }

  it("a final-refusal exit hint mid-ladder escalates to resolution", async () => {
    await reachNegotiation();
    provider.queueInference(
      inferencePayload({ intent: "refuses", exit_hint: "final_refusal" }),
    );
    provider.queueGeneration(
      textReply("Understood. Your account is being handed to our human team."),
    );
    const result = await orchestrator.processBorrowerMessage(CID, "This is my final answer");
    expect(result.state).toBe("resolution");
    expect(result.disposition).toBe("escalated");
    const state = getConversationState(db, CID);
    expect(state?.disposition).toBe("escalated");
    expect(state?.escalationReason).toBe("repeated_refusal");
    expect(state?.ladder).toBeNull();
  });

  it("a rule-level DNC message short-circuits with a canned handoff, no LLM calls", async () => {
    const callsBefore = provider.requests.length;
    const result = await orchestrator.processBorrowerMessage(CID, "Do not contact me again.");
    expect(result.state).toBe("resolution");
    expect(result.disposition).toBe("escalated");
    expect(result.reply).toBe(HANDOFF_MESSAGES.do_not_contact);
    expect(provider.requests.length).toBe(callsBefore); // zero LLM calls this turn
    expect(getConversationState(db, CID)?.escalationReason).toBe("do_not_contact");
  });

  it("terminal conversations short-circuit with a canned response, no LLM", async () => {
    await orchestrator.processBorrowerMessage(CID, "Do not contact me again.");
    const callsBefore = provider.requests.length;
    const result = await orchestrator.processBorrowerMessage(CID, "are you still there");
    expect(result.reply).toBe(ESCALATED_CANNED_RESPONSE);
    expect(result.state).toBe("resolution");
    expect(provider.requests.length).toBe(callsBefore);
  });
});

// ---------------------------------------------------------------------------
// Credit-score gate
// ---------------------------------------------------------------------------

describe("credit-score gate", () => {
  async function reachSettlementRung() {
    provider.queueInference(inferencePayload({ entry: "intent_discovery" }));
    provider.queueGeneration(textReply("How can we help?"));
    await orchestrator.processBorrowerMessage(CID, "hello");
    provider.queueInference(inferencePayload({ intent: "wants_settlement" }));
    provider.queueGeneration(textReply("Full balance is ₹84,500."));
    await orchestrator.processBorrowerMessage(CID, "what are my options");
    // Decline rung 1 twice → descend to rung 2 (settlement offer).
    provider.queueInference(inferencePayload({ intent: "refuses" }));
    provider.queueGeneration(textReply("Full payment saves you the most."));
    await orchestrator.processBorrowerMessage(CID, "no, too much");
    provider.queueInference(inferencePayload({ intent: "refuses" }));
    provider.queueGeneration(textReply("We can offer a settlement at ₹71,800."));
  }

  it("discloses the credit-score impact when the ladder reaches the settlement rung", async () => {
    await reachSettlementRung();
    const result = await orchestrator.processBorrowerMessage(CID, "still too much");
    expect(getConversationState(db, CID)?.ladder?.rung).toBe(2);
    expect(result.reply).toContain(CREDIT_SCORE_DISCLOSURE);
    expect(getConversationState(db, CID)?.creditScoreDisclosed).toBe(true);
  });

  it("a settlement commitment is refused in commitment state before disclosure", async () => {
    // Enter commitment directly off rung 1 — no disclosure has happened.
    provider.queueInference(inferencePayload({ entry: "intent_discovery" }));
    provider.queueGeneration(textReply("How can we help?"));
    await orchestrator.processBorrowerMessage(CID, "hello");
    provider.queueInference(inferencePayload({ intent: "wants_settlement" }));
    provider.queueGeneration(textReply("Full balance is ₹84,500."));
    await orchestrator.processBorrowerMessage(CID, "options?");
    provider.queueInference(inferencePayload({ intent: "wants_closure" }));
    provider.queueGeneration(
      {
        text: "Recording the settlement.",
        toolCalls: [
          toolCall("record_payment_commitment", { amount: 71800, due_date: FUTURE_DATE }),
        ],
      },
      textReply("Let me note something important first."),
    );
    const result = await orchestrator.processBorrowerMessage(CID, "I'll take the settlement");
    expect(result.state).toBe("commitment");
    expect(result.toolCalls[0].result).toMatchObject({
      error: expect.stringContaining("credit-score disclosure"),
    });
    expect(
      db.select().from(paymentCommitments).where(eq(paymentCommitments.conversationId, CID)).all(),
    ).toHaveLength(0);
  });

  it("a settlement commitment succeeds after the disclosure", async () => {
    await reachSettlementRung();
    await orchestrator.processBorrowerMessage(CID, "still too much"); // rung 2 + disclosure
    provider.queueInference(inferencePayload({ intent: "wants_settlement" }));
    provider.queueGeneration(
      {
        text: "Recording it.",
        toolCalls: [
          toolCall("record_payment_commitment", { amount: 71800, due_date: FUTURE_DATE }),
        ],
      },
      textReply("Confirmed: ₹71,800 by 2026-01-07."),
    );
    const result = await orchestrator.processBorrowerMessage(CID, "okay, I accept");
    expect(result.state).toBe("commitment");
    expect(result.toolCalls[0].result).toMatchObject({ status: "pending", amount: 71800 });
  });
});

// ---------------------------------------------------------------------------
// Per-state tool allowlists
// ---------------------------------------------------------------------------

describe("per-state tool allowlists", () => {
  it("negotiation cannot call record_payment_commitment; the error goes back as a tool result", async () => {
    provider.queueInference(inferencePayload({ entry: "intent_discovery" }));
    provider.queueGeneration(textReply("How can we help?"));
    await orchestrator.processBorrowerMessage(CID, "hello");
    provider.queueInference(inferencePayload({ intent: "wants_settlement" }));
    provider.queueGeneration(
      {
        text: "Recording directly.",
        toolCalls: [
          toolCall("record_payment_commitment", { amount: 84500, due_date: FUTURE_DATE }),
        ],
      },
      textReply("Your balance is ₹84,500."),
    );
    const result = await orchestrator.processBorrowerMessage(CID, "let's do this");
    expect(result.state).toBe("negotiation");
    expect(result.toolCalls[0].result).toMatchObject({
      error: expect.stringContaining("not allowed in state 'negotiation'"),
    });
    // No commitment was recorded, and the state did not move.
    expect(
      db.select().from(paymentCommitments).where(eq(paymentCommitments.conversationId, CID)).all(),
    ).toHaveLength(0);
  });

  it("hardship_understanding never sees settlement tools", async () => {
    provider.queueInference(
      inferencePayload({ intent: "hardship", entry: "hardship_understanding" }),
    );
    provider.queueGeneration((request) => {
      expect(request.tools!.map((tool) => tool.name)).toEqual(
        getStateDefinition("hardship_understanding").tools,
      );
      expect(request.tools!.map((tool) => tool.name)).not.toContain("record_payment_commitment");
      expect(request.tools!.map((tool) => tool.name)).not.toContain("calculate_settlement_options");
      return textReply("I'm sorry — tell me more.");
    });
    await orchestrator.processBorrowerMessage(CID, "times are tough");
  });
});

// ---------------------------------------------------------------------------
// Agent-draft compliance
// ---------------------------------------------------------------------------

describe("agent-draft compliance", () => {
  it("regenerates a violating draft once", async () => {
    provider.queueInference(inferencePayload({ entry: "intent_discovery" }));
    provider.queueGeneration(
      textReply("Pay now or we will blacklist you."),
      textReply("Your balance is due. Can you pay by Friday?"),
    );
    const result = await orchestrator.processBorrowerMessage(CID, "hello");
    expect(result.reply).toBe("Your balance is due. Can you pay by Friday?");
    expect(provider.requests.at(-1)!.systemPrompt).toContain("violated agent-side compliance rules");
  });

  it("falls back to a safe canned line when the regeneration also violates", async () => {
    provider.queueInference(inferencePayload({ entry: "intent_discovery" }));
    provider.queueGeneration(
      textReply("Pay or we will blacklist you."),
      textReply("We will seize your assets, idiot."),
    );
    const result = await orchestrator.processBorrowerMessage(CID, "hello");
    expect(result.reply).toBe(SAFE_FALLBACK_RESPONSE);
  });
});

// ---------------------------------------------------------------------------
// System events
// ---------------------------------------------------------------------------

describe("system events", () => {
  it("timeout routes to resolution(dormant)", async () => {
    provider.queueInference(inferencePayload({ entry: "intent_discovery" }));
    provider.queueGeneration(textReply("How can we help?"));
    await orchestrator.processBorrowerMessage(CID, "hello");
    const result = await orchestrator.processSystemEvent(CID, { type: "timeout" });
    expect(result.state).toBe("resolution");
    expect(result.disposition).toBe("dormant");
    expect(getConversationState(db, CID)?.disposition).toBe("dormant");
  });

  it("a borrower message wakes a dormant conversation back into a progression state", async () => {
    provider.queueInference(inferencePayload({ entry: "intent_discovery" }));
    provider.queueGeneration(textReply("How can we help?"));
    await orchestrator.processBorrowerMessage(CID, "hello");
    await orchestrator.processSystemEvent(CID, { type: "timeout" });

    provider.queueInference(inferencePayload({ intent: "wants_settlement" }));
    provider.queueGeneration(textReply("Welcome back. Your balance is ₹84,500."));
    const result = await orchestrator.processBorrowerMessage(CID, "hi, I'm back to pay");
    expect(result.state).toBe("negotiation");
    expect(result.disposition).toBeNull();
    expect(getConversationState(db, CID)?.disposition).toBeNull();
  });

  it("payment_received marks the pending commitment paid and closes paid_closed", async () => {
    provider.queueInference(inferencePayload({ entry: "intent_discovery" }));
    provider.queueGeneration(textReply("How can we help?"));
    await orchestrator.processBorrowerMessage(CID, "hello");
    provider.queueInference(inferencePayload({ intent: "wants_settlement" }));
    provider.queueGeneration(textReply("Your balance is ₹84,500."));
    await orchestrator.processBorrowerMessage(CID, "options?");
    provider.queueInference(inferencePayload({ intent: "wants_closure" }));
    provider.queueGeneration(
      {
        text: "Locking it in.",
        toolCalls: [
          toolCall("record_payment_commitment", { amount: 84500, due_date: FUTURE_DATE }),
        ],
      },
      textReply("Confirmed."),
    );
    await orchestrator.processBorrowerMessage(CID, "I'll pay in full");
    const result = await orchestrator.processSystemEvent(CID, { type: "payment_received" });
    expect(result.state).toBe("resolution");
    expect(result.disposition).toBe("paid_closed");
    const commitment = db
      .select()
      .from(paymentCommitments)
      .where(eq(paymentCommitments.conversationId, CID))
      .all()[0];
    expect(commitment.status).toBe("paid");
    expect(commitment.paymentReceivedAt).not.toBeNull();
  });

  it("zcm_timeout escalates; zcm_response leaves the state unchanged", async () => {
    provider.queueInference(inferencePayload({ entry: "intent_discovery" }));
    provider.queueGeneration(textReply("How can we help?"));
    await orchestrator.processBorrowerMessage(CID, "hello");

    const unchanged = await orchestrator.processSystemEvent(CID, { type: "zcm_response" });
    expect(unchanged.state).toBe("intent_discovery");

    const escalated = await orchestrator.processSystemEvent(CID, { type: "zcm_timeout" });
    expect(escalated.state).toBe("resolution");
    expect(escalated.disposition).toBe("escalated");
    expect(getConversationState(db, CID)?.escalationReason).toBe("zcm_timeout");
  });
});
