/**
 * 5-state machine tests: transition matrix (legal/illegal), entry routing,
 * dormant wake-up, global exit hints, terminal dispositions.
 */
import { describe, expect, it } from "vitest";
import {
  assertTransition,
  canTransition,
  DORMANT_WAKE_UP_STATES,
  EXIT_HINTS,
  IllegalTransitionError,
  INITIAL_STATE,
  legalTargets,
  resolveExitHint,
  routeEntry,
} from "../lib/agent/state-machine";
import { AGENT_STATES, type AgentState, type MachineState } from "../lib/agent/types";

describe("entry routing", () => {
  it("initial state is the unrouted pseudo-state", () => {
    expect(INITIAL_STATE).toBe("unrouted");
  });

  it("unrouted may only enter the two entry states", () => {
    expect(canTransition("unrouted", "intent_discovery")).toBe(true);
    expect(canTransition("unrouted", "hardship_understanding")).toBe(true);
    expect(canTransition("unrouted", "negotiation")).toBe(false);
    expect(canTransition("unrouted", "commitment")).toBe(false);
    expect(canTransition("unrouted", "resolution")).toBe(false);
    expect(canTransition("unrouted", "unrouted")).toBe(false);
  });

  it("LLM routing call picks the entry state from the first-turn intent", () => {
    expect(routeEntry("hardship")).toBe("hardship_understanding");
    for (const intent of [
      "unclear",
      "wants_settlement",
      "wants_closure",
      "refuses",
      "disputes",
      "asks_time",
    ] as const) {
      expect(routeEntry(intent)).toBe("intent_discovery");
    }
  });
});

describe("transition matrix", () => {
  it("progression states self-loop (recursive ladders)", () => {
    for (const state of [
      "intent_discovery",
      "hardship_understanding",
      "negotiation",
      "commitment",
    ] as const) {
      expect(canTransition(state, state)).toBe(true);
    }
  });

  it("legal transitions", () => {
    const legal: [MachineState, AgentState][] = [
      ["intent_discovery", "hardship_understanding"],
      ["hardship_understanding", "intent_discovery"],
      ["intent_discovery", "negotiation"],
      ["hardship_understanding", "negotiation"],
      ["intent_discovery", "commitment"],
      ["hardship_understanding", "commitment"],
      ["intent_discovery", "resolution"],
      ["hardship_understanding", "resolution"],
      ["negotiation", "commitment"],
      ["negotiation", "resolution"],
      ["commitment", "negotiation"], // renegotiation hint back to rung 3
      ["commitment", "resolution"],
    ];
    for (const [from, to] of legal) {
      expect(canTransition(from, to), `${from} -> ${to}`).toBe(true);
    }
  });

  it("illegal transitions", () => {
    const illegal: [MachineState, AgentState][] = [
      ["negotiation", "intent_discovery"],
      ["negotiation", "hardship_understanding"],
      ["commitment", "intent_discovery"],
      ["commitment", "hardship_understanding"],
      ["resolution", "commitment"], // even dormant wake-up excludes commitment
      ["resolution", "resolution"],
    ];
    for (const [from, to] of illegal) {
      expect(canTransition(from, to, { disposition: "dormant" }), `${from} -> ${to}`).toBe(false);
    }
  });

  it("assertTransition throws IllegalTransitionError on illegal moves", () => {
    expect(() => assertTransition("negotiation", "intent_discovery")).toThrow(
      IllegalTransitionError,
    );
    expect(() => assertTransition("unrouted", "negotiation")).toThrow(
      IllegalTransitionError,
    );
    expect(() => assertTransition("commitment", "resolution")).not.toThrow();
  });
});

describe("dormant wake-up and terminal dispositions", () => {
  it("resolution(dormant) may wake into exactly the three progression states", () => {
    expect(DORMANT_WAKE_UP_STATES).toEqual([
      "intent_discovery",
      "hardship_understanding",
      "negotiation",
    ]);
    expect(legalTargets("resolution", { disposition: "dormant" })).toEqual([
      "intent_discovery",
      "hardship_understanding",
      "negotiation",
    ]);
  });

  it("resolution(escalated) and resolution(paid_closed) are terminal", () => {
    for (const disposition of ["escalated", "paid_closed"] as const) {
      expect(legalTargets("resolution", { disposition })).toEqual([]);
      for (const to of AGENT_STATES) {
        expect(canTransition("resolution", to, { disposition })).toBe(false);
      }
      expect(() =>
        assertTransition("resolution", "intent_discovery", { disposition }),
      ).toThrow(IllegalTransitionError);
    }
  });

  it("resolution without a settled disposition is also closed", () => {
    expect(canTransition("resolution", "negotiation", {})).toBe(false);
  });
});

describe("global exit hints", () => {
  it("every hint routes somewhere reachable from every active state", () => {
    const activeStates: AgentState[] = [
      "intent_discovery",
      "hardship_understanding",
      "negotiation",
      "commitment",
    ];
    for (const hint of EXIT_HINTS) {
      const routing = resolveExitHint(hint);
      for (const from of activeStates) {
        expect(
          canTransition(from, routing.state),
          `${hint}: ${from} -> ${routing.state}`,
        ).toBe(true);
      }
    }
  });

  it("threat/abuse/hardship/refusal/dispute hints escalate to resolution", () => {
    const expected = {
      legal_threat: "legal_threat",
      do_not_contact: "do_not_contact",
      abuse: "abuse",
      severe_hardship: "severe_hardship",
      final_refusal: "repeated_refusal",
      dispute: "dispute",
    } as const;
    for (const [hint, reason] of Object.entries(expected)) {
      const routing = resolveExitHint(hint as keyof typeof expected);
      expect(routing.state).toBe("resolution");
      expect(routing.disposition).toBe("escalated");
      expect(routing.escalationReason).toBe(reason);
    }
  });

  it("'already paid' routes to commitment for the confirm flow", () => {
    const routing = resolveExitHint("already_paid");
    expect(routing.state).toBe("commitment");
    expect(routing.disposition).toBeNull();
  });
});
