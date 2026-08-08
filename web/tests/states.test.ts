/**
 * State definitions integrity: all 5 states carry the 4 required components
 * (behaviour / variance / style / tools), ladders are structured data, and
 * every allowlisted tool is a real registered tool.
 */
import { describe, expect, it } from "vitest";
import {
  getStateDefinition,
  STATE_DEFINITIONS,
  type StateDefinition,
} from "../lib/agent/states";
import { TOOL_DEFINITIONS } from "../lib/agent/tools/registry";
import { AGENT_STATES, type AgentState, type ToolName } from "../lib/agent/types";

const all = Object.values(STATE_DEFINITIONS);

describe("registry completeness", () => {
  it("defines exactly the 5 states", () => {
    expect(Object.keys(STATE_DEFINITIONS).sort()).toEqual([...AGENT_STATES].sort());
    for (const name of AGENT_STATES) {
      expect(getStateDefinition(name).name).toBe(name);
    }
  });

  it("every state has all 4 components", () => {
    for (const def of all) {
      expect(typeof def.behaviour, def.name).toBe("string");
      expect(def.behaviour.length, def.name).toBeGreaterThan(40);
      expect(def.variance.ladders.length, def.name).toBeGreaterThan(0);
      expect(Array.isArray(def.variance.routing), def.name).toBe(true);
      expect(typeof def.style.tonality, def.name).toBe("string");
      expect(def.style.maxSentences, def.name).toBeGreaterThan(0);
      expect(def.style.languageRules.length, def.name).toBeGreaterThan(10);
      expect(def.tools.length, def.name).toBeGreaterThan(0);
    }
  });

  it("ladders are structured: sequential rungs with loop limits and routing", () => {
    for (const def of all) {
      for (const ladder of def.variance.ladders) {
        expect(ladder.rungs.length, `${def.name}/${ladder.key}`).toBeGreaterThan(0);
        ladder.rungs.forEach((rung, i) => {
          expect(rung.rung, `${ladder.key} rung order`).toBe(i + 1);
          expect(rung.maxLoops, `${ladder.key}/${rung.key}`).toBeGreaterThan(0);
          expect(rung.goal.length, `${ladder.key}/${rung.key}`).toBeGreaterThan(5);
          expect(rung.detail.length, `${ladder.key}/${rung.key}`).toBeGreaterThan(20);
          expect(rung.onAccept.length, `${ladder.key}/${rung.key}`).toBeGreaterThan(0);
        });
      }
    }
  });

  it("every allowlisted tool is a real registered tool", () => {
    for (const def of all) {
      for (const tool of def.tools) {
        expect(
          TOOL_DEFINITIONS[tool],
          `${def.name} allowlists unknown tool '${tool}'`,
        ).toBeDefined();
        expect(TOOL_DEFINITIONS[tool].parameters.type).toBe("object");
      }
    }
  });
});

describe("per-state tool allowlists match the plan", () => {
  const expected: Record<string, ToolName[]> = {
    intent_discovery: [
      "get_borrower_profile",
      "get_customer_details",
      "schedule_follow_up",
      "escalate_to_human",
    ],
    hardship_understanding: [
      "get_borrower_profile",
      "get_acceptable_due_date",
      "schedule_follow_up",
      "escalate_to_human",
    ],
    negotiation: [
      "get_customer_details",
      "calculate_settlement_options",
      "get_acceptable_due_date",
      "get_borrower_profile",
      "schedule_follow_up",
      "escalate_to_human",
    ],
    commitment: [
      "record_payment_commitment",
      "get_acceptable_due_date",
      "get_customer_details",
      "schedule_follow_up",
      "escalate_to_human",
    ],
    resolution: ["escalate_to_human", "schedule_follow_up", "get_borrower_profile"],
  };

  for (const [state, tools] of Object.entries(expected)) {
    it(`${state} allowlist`, () => {
      expect(getStateDefinition(state as AgentState).tools).toEqual(tools);
    });
  }

  it("hardship_understanding has no settlement/payment tools", () => {
    const tools = getStateDefinition("hardship_understanding").tools;
    expect(tools).not.toContain("calculate_settlement_options");
    expect(tools).not.toContain("record_payment_commitment");
  });
});

describe("state-specific mechanics", () => {
  it("negotiation carries the credit-score gate mechanics", () => {
    const gate = getStateDefinition("negotiation").variance.creditScoreGate;
    expect(gate).toBeDefined();
    expect(gate!.required).toBe(true);
    expect(gate!.oncePerConversation).toBe(true);
    expect(gate!.appliesBefore).toBe("settlement_acceptance");
    expect(gate!.trackedBy).toContain("credit_score_disclosed");
  });

  it("negotiation ladder has 4 rungs, each looping max 2, gate on rung 2", () => {
    const ladder = getStateDefinition("negotiation").variance.ladders.find(
      (l) => l.key === "negotiation_ladder",
    )!;
    expect(ladder.recursive).toBe(true);
    expect(ladder.rungs.map((r) => r.key)).toEqual([
      "full_payment",
      "settlement_offer",
      "structured_plans",
      "final_best",
    ]);
    for (const rung of ladder.rungs) expect(rung.maxLoops).toBe(2);
    expect(ladder.rungs[1].detail.toLowerCase()).toContain("credit score");
    expect(ladder.rungs[3].onDecline).toBe("route");
  });

  it("intent_discovery: max 2 rephrases then menu simplification, soft refusal probed once", () => {
    const def = getStateDefinition("intent_discovery");
    expect(def.variance.loopLimits.rephrase).toBe(2);
    expect(def.variance.loopLimits.soft_refusal_probe).toBe(1);
    const ladder = def.variance.ladders.find((l) => l.key === "willingness_probe")!;
    expect(ladder.rungs.map((r) => r.key)).toContain("menu_simplification");
    expect(ladder.rungs[1].maxLoops).toBe(2);
    const dispute = def.variance.routing.find((r) => r.when === "disputes");
    expect(dispute?.disposition).toBe("escalated");
  });

  it("hardship_understanding: de-escalation loop max 2, routes on severity", () => {
    const def = getStateDefinition("hardship_understanding");
    expect(def.variance.loopLimits.deescalation).toBe(2);
    const severe = def.variance.routing.find((r) => r.when === "severe hardship");
    expect(severe?.target).toBe("resolution");
    expect(severe?.escalationReason).toBe("severe_hardship");
    const noCapacity = def.variance.routing.find((r) => r.disposition === "dormant");
    expect(noCapacity).toBeDefined();
  });

  it("commitment: date counter max 2, one renegotiation hint to negotiation rung 3", () => {
    const def = getStateDefinition("commitment");
    expect(def.variance.loopLimits.date_counter).toBe(2);
    expect(def.variance.loopLimits.renegotiation_hint).toBe(1);
    const reminder = def.variance.ladders.find((l) => l.key === "reminder_ladder")!;
    expect(reminder.rungs.map((r) => r.key)).toEqual([
      "pre_due_reminder",
      "due_day_reminder",
      "missed",
    ]);
    expect(reminder.rungs[2].detail).toContain("rung 3");
  });

  it("resolution: handoff templates per escalation reason code, dormant wake-up routing", () => {
    const def = getStateDefinition("resolution");
    const templates = def.variance.handoffTemplates!;
    for (const reason of [
      "legal_threat",
      "do_not_contact",
      "abuse",
      "severe_hardship",
      "dispute",
      "zcm_timeout",
      "repeated_refusal",
    ] as const) {
      expect(templates[reason]?.length, reason).toBeGreaterThan(20);
    }
    const wakeUpTargets = def.variance.routing
      .filter((r) => r.when.startsWith("dormant wake-up"))
      .map((r) => r.target);
    expect(wakeUpTargets).toEqual(
      expect.arrayContaining(["intent_discovery", "hardship_understanding", "negotiation"]),
    );
  });
});

describe("style configs", () => {
  it("sentence caps match the plan", () => {
    const caps: [StateDefinition["name"], number][] = [
      ["intent_discovery", 3],
      ["hardship_understanding", 4],
      ["negotiation", 3],
      ["commitment", 2],
      ["resolution", 2],
    ];
    for (const [name, cap] of caps) {
      expect(getStateDefinition(name).style.maxSentences).toBe(cap);
    }
  });
});
