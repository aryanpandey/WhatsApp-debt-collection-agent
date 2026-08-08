/**
 * Showcase export tests: export a fixture showcase conversation to a temp
 * directory and assert the written JSON matches the UI contract shapes
 * exactly — and that unrelated files already in the output directory are
 * never deleted.
 */
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import type { MachineState, ToolName } from "../lib/agent/types";
import { createDb, type Db, type Sqlite } from "../lib/db/client";
import { migrateDb } from "../lib/db/migrate";
import { insertTurn, upsertBorrowerProfile } from "../lib/db/queries";
import { DEMO_BORROWERS } from "../lib/db/seed-data";
import { exportShowcase } from "../lib/eval/showcase-export";

// yash-pandey: english, pos 129750, tos 147900, floor 98000, settlement 110000
const PROFILE = DEMO_BORROWERS[1];
const CID = "showcase-cooperative-payer-20260105-060000";
const TS = "2026-01-05T06:00:00.000Z";

let db: Db;
let sqlite: Sqlite;
let outDir: string;

function addTurn(turn: {
  turnIndex: number;
  inboundText?: string;
  stateBefore: MachineState;
  stateAfter: MachineState;
  intent?: string;
  toolCalls?: { name: ToolName; arguments: Record<string, unknown>; result: unknown }[];
  outbound?: string;
}): void {
  insertTurn(db, {
    conversationId: CID,
    turnIndex: turn.turnIndex,
    timestamp: TS,
    inboundType: "borrower_message",
    inboundPayload: { text: turn.inboundText ?? "" },
    stateBefore: turn.stateBefore,
    stateAfter: turn.stateAfter,
    classification: turn.intent ? { intent: turn.intent, confidence: "high", exit_hint: null } : null,
    toolCalls:
      turn.toolCalls?.map((call) => ({
        name: call.name,
        arguments: call.arguments,
        result: call.result,
        calledAt: TS,
      })) ?? null,
    outboundMessage: turn.outbound ?? null,
  });
}

beforeEach(() => {
  ({ db, sqlite } = createDb(":memory:"));
  migrateDb(db);
  upsertBorrowerProfile(db, {
    ...PROFILE,
    conversationId: CID,
    metadata: {
      ...PROFILE.metadata,
      showcase: {
        persona: "cooperative-payer",
        title: "Cooperative Payer",
        provider: "anthropic",
        model: "claude-sonnet-4-5",
      },
    },
  });

  addTurn({
    turnIndex: 1,
    inboundText: "Hi, what do I owe?",
    stateBefore: "unrouted",
    stateAfter: "intent_discovery",
    intent: "unclear",
    outbound: "Your outstanding amount is ₹1,29,750.",
  });
  addTurn({
    turnIndex: 2,
    inboundText: "I can pay in full.",
    stateBefore: "intent_discovery",
    stateAfter: "negotiation",
    intent: "wants_closure",
    toolCalls: [
      { name: "get_customer_details", arguments: {}, result: { pos: 129750, tos: 147900 } },
    ],
    outbound: "Your payment amount is ₹1,29,750 in full.",
  });
  addTurn({
    turnIndex: 3,
    inboundText: "Okay, I will pay by Thursday.",
    stateBefore: "negotiation",
    stateAfter: "commitment",
    intent: "wants_closure",
    toolCalls: [
      {
        name: "record_payment_commitment",
        arguments: { amount: 129750, due_date: "2026-01-09" },
        result: { status: "pending", amount: 129750 },
      },
    ],
    outbound: "Confirmed: payment of ₹1,29,750 by 2026-01-09.",
  });

  outDir = fs.mkdtempSync(path.join(os.tmpdir(), "showcase-export-test-"));
  return () => sqlite.close();
});

afterEach(() => {
  fs.rmSync(outDir, { recursive: true, force: true });
});

describe("exportShowcase", () => {
  it("writes conversation JSON matching the UI contract exactly", () => {
    exportShowcase(db, { conversationIds: [CID], outDir });

    const conversation = JSON.parse(
      fs.readFileSync(path.join(outDir, "conversations", `${CID}.json`), "utf8"),
    );
    expect(Object.keys(conversation).sort()).toEqual(
      [
        "id",
        "title",
        "persona",
        "provider",
        "model",
        "createdAt",
        "statesTraversed",
        "toolsUsed",
        "qualityScore",
        "riskScore",
        "violations",
        "turns",
      ].sort(),
    );
    expect(conversation).toMatchObject({
      id: CID,
      title: "Cooperative Payer",
      persona: "cooperative-payer",
      provider: "anthropic",
      model: "claude-sonnet-4-5",
      createdAt: TS,
      statesTraversed: ["intent_discovery", "negotiation", "commitment"],
      toolsUsed: ["get_customer_details", "record_payment_commitment"],
    });
    expect(typeof conversation.qualityScore).toBe("number");
    expect(typeof conversation.riskScore).toBe("number");
    expect(conversation.violations).toEqual([]);

    // Transcript: borrower first, then agent per turn; agent turns carry
    // state + tool calls in the contract shape.
    expect(conversation.turns).toHaveLength(6);
    expect(conversation.turns[0]).toEqual({ speaker: "borrower", text: "Hi, what do I owe?" });
    expect(conversation.turns[3]).toEqual({
      speaker: "agent",
      text: "Your payment amount is ₹1,29,750 in full.",
      state: "negotiation",
      toolCalls: [
        { tool: "get_customer_details", args: {}, result: { pos: 129750, tos: 147900 } },
      ],
    });
    for (const turn of conversation.turns) {
      expect(["agent", "borrower"]).toContain(turn.speaker);
      expect(typeof turn.text).toBe("string");
    }
  });

  it("writes metrics.json matching the UI contract exactly", () => {
    exportShowcase(db, { conversationIds: [CID], outDir });

    const metrics = JSON.parse(fs.readFileSync(path.join(outDir, "metrics.json"), "utf8"));
    expect(Object.keys(metrics).sort()).toEqual(
      [
        "generatedAt",
        "conversationCount",
        "avgQuality",
        "avgRisk",
        "totalViolations",
        "violationsByType",
        "stateTransitionCounts",
        "toolUsageCounts",
        "compliancePassRate",
        "perConversation",
      ].sort(),
    );
    expect(metrics.conversationCount).toBe(1);
    expect(metrics.totalViolations).toBe(0);
    expect(metrics.compliancePassRate).toBe(1);
    expect(metrics.toolUsageCounts).toEqual({
      get_customer_details: 1,
      record_payment_commitment: 1,
    });
    expect(metrics.stateTransitionCounts["unrouted->intent_discovery"]).toBe(1);
    expect(metrics.stateTransitionCounts["negotiation->commitment"]).toBe(1);
    expect(metrics.perConversation).toHaveLength(1);
    expect(Object.keys(metrics.perConversation[0]).sort()).toEqual(
      ["id", "title", "quality", "risk", "violationCount"].sort(),
    );
    expect(metrics.perConversation[0]).toMatchObject({ id: CID, title: "Cooperative Payer" });
  });

  it("never deletes unrelated files already in the conversations directory", () => {
    const conversationsDir = path.join(outDir, "conversations");
    fs.mkdirSync(conversationsDir, { recursive: true });
    const fixturePath = path.join(conversationsDir, "ui-placed-fixture.json");
    fs.writeFileSync(fixturePath, "{}\n");

    exportShowcase(db, { conversationIds: [CID], outDir });

    expect(fs.existsSync(fixturePath)).toBe(true);
    expect(fs.readFileSync(fixturePath, "utf8")).toBe("{}\n");
  });
});
