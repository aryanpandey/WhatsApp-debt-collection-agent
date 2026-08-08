/**
 * Micro-state engine tests: belief math validated against the Python
 * semantics (src/state/micro_states.py), robust JSON parsing, and the
 * single-call inference (beliefs + intent + entry routing + exit hint)
 * through a fake ChatProvider.
 */
import { describe, expect, it } from "vitest";
import {
  BeliefDistribution,
  MicroStateBeliefUpdater,
  MicroStateEngine,
  parseJsonObject,
  ProbabilisticMicroState,
} from "../lib/agent/micro-state";
import type { ChatProvider, ChatRequest, ChatResponse } from "../lib/agent/providers/types";

// ---------------------------------------------------------------------------
// BeliefDistribution math (ported semantics)
// ---------------------------------------------------------------------------

describe("BeliefDistribution", () => {
  it("normalizes raw scores; zero totals fall back to uniform", () => {
    const dist = BeliefDistribution.fromScores(
      { high: 3, medium: 1, low: 0 },
      ["high", "medium", "low"],
    );
    expect(dist.probability("high")).toBeCloseTo(0.75);
    expect(dist.probability("medium")).toBeCloseTo(0.25);
    expect(dist.probability("low")).toBe(0);

    const uniform = BeliefDistribution.fromScores({}, ["a", "b"]);
    expect(uniform.probability("a")).toBeCloseTo(0.5);
  });

  it("computes normalized entropy (uniform = 1, delta = 0)", () => {
    expect(BeliefDistribution.uniform(["a", "b", "c"]).entropy()).toBeCloseTo(1);
    expect(
      BeliefDistribution.fromScores({ a: 1, b: 0, c: 0 }, ["a", "b", "c"]).entropy(),
    ).toBeCloseTo(0);
  });

  it("projects a hard label only past the confidence and margin thresholds", () => {
    const confident = BeliefDistribution.fromScores(
      { a: 0.6, b: 0.3, c: 0.1 },
      ["a", "b", "c"],
    ).project();
    expect(confident).toMatchObject({ label: "a", isConfident: true });
    expect(confident.margin).toBeCloseTo(0.3);

    // top probability below 0.55 → unknown
    expect(
      BeliefDistribution.fromScores({ a: 0.5, b: 0.3, c: 0.2 }, ["a", "b", "c"]).project()
        .label,
    ).toBe("unknown");
    // margin below 0.15 → unknown
    expect(
      BeliefDistribution.fromScores({ a: 0.56, b: 0.44 }, ["a", "b"]).project().label,
    ).toBe("unknown");
  });

  it("blends prior and likelihood with alpha smoothing (Python blend_with)", () => {
    // prior: uniform over 3 labels (1/3 each); likelihood: {high: 0.8, medium: 0.2}
    // alpha 0.6 → posterior high = 0.6*(1/3) + 0.4*0.8 = 0.52
    const prior = BeliefDistribution.uniform(["high", "medium", "low"]);
    const likelihood = BeliefDistribution.fromScores(
      { high: 0.8, medium: 0.2, low: 0 },
      ["high", "medium", "low"],
    );
    const posterior = prior.blendWith(likelihood, 0.6);
    expect(posterior.probability("high")).toBeCloseTo(0.52);
    expect(posterior.probability("medium")).toBeCloseTo(0.6 / 3 + 0.4 * 0.2);
    expect(posterior.probability("low")).toBeCloseTo(0.6 / 3);
  });
});

describe("MicroStateBeliefUpdater", () => {
  const likelihood = () =>
    ProbabilisticMicroState.fromLikelihoods({
      atp: { can_pay_full: 0.7, can_pay_partial: 0.3 },
      wtp: { willing: 0.6, hesitant: 0.4 },
      trust: { high: 1 },
      cooperation: { cooperative: 1 },
      urgency: { medium: 1 },
      phase: { negotiation: 1 },
    });

  it("returns the likelihood untouched when there is no prior", () => {
    const posterior = new MicroStateBeliefUpdater().update(null, likelihood());
    expect(posterior.probability("atp", "can_pay_full")).toBeCloseTo(0.7);
    expect(posterior.meta?.alpha).toBe(0);
  });

  it("smooths against the prior with alpha=0.6 (Python update)", () => {
    // prior trust: {high: 0.5, medium: 0.5, low: 0}; likelihood trust: {high: 1}
    // posterior high = 0.6*0.5 + 0.4*1 = 0.7
    const prior = ProbabilisticMicroState.fromLikelihoods({
      atp: { cannot_pay: 1 },
      wtp: { refusing: 1 },
      trust: { high: 0.5, medium: 0.5 },
      cooperation: { evasive: 1 },
      urgency: { low: 1 },
      phase: { discovery: 1 },
    });
    const posterior = new MicroStateBeliefUpdater().update(prior, likelihood());
    expect(posterior.probability("trust", "high")).toBeCloseTo(0.7);
    expect(posterior.probability("atp", "cannot_pay")).toBeCloseTo(0.6);
    expect(posterior.meta?.alpha).toBeCloseTo(0.6);
    expect(posterior.meta?.strongSignal).toBe(false);
  });

  it("uses the strong-signal alpha (0.2) for strong signals", () => {
    // strong signal → posterior = 0.2*prior + 0.8*likelihood
    const prior = ProbabilisticMicroState.fromLikelihoods({
      atp: { cannot_pay: 1 },
      wtp: { refusing: 1 },
      trust: { low: 1 },
      cooperation: { hostile: 1 },
      urgency: { high: 1 },
      phase: { discovery: 1 },
    });
    const posterior = new MicroStateBeliefUpdater().update(prior, likelihood(), true);
    expect(posterior.probability("atp", "can_pay_full")).toBeCloseTo(0.8 * 0.7);
    expect(posterior.meta?.alpha).toBeCloseTo(0.2);
    expect(posterior.meta?.strongSignal).toBe(true);
  });

  it("rejects out-of-range alphas", () => {
    expect(() => new MicroStateBeliefUpdater(1.5)).toThrow();
    const prior = BeliefDistribution.uniform(["a"]);
    expect(() => prior.blendWith(BeliefDistribution.uniform(["a"]), -0.1)).toThrow();
  });
});

// ---------------------------------------------------------------------------
// parseJsonObject (ported from src/nlp/json_output.py)
// ---------------------------------------------------------------------------

describe("parseJsonObject", () => {
  it("parses a plain JSON object", () => {
    expect(parseJsonObject('{"a": 1}')).toEqual({ a: 1 });
  });

  it("strips markdown fences", () => {
    expect(parseJsonObject('```json\n{"a": 1}\n```')).toEqual({ a: 1 });
    expect(parseJsonObject('```\n{"a": 1}\n```')).toEqual({ a: 1 });
  });

  it("extracts the object from surrounding prose", () => {
    expect(parseJsonObject('Here is the result:\n{"a": 1}\nHope that helps.')).toEqual({ a: 1 });
  });

  it("rejects non-object JSON and unparseable text", () => {
    expect(() => parseJsonObject("[1, 2]")).toThrow(/JSON object/);
    expect(() => parseJsonObject("no json here")).toThrow();
  });
});

// ---------------------------------------------------------------------------
// MicroStateEngine inference via a fake ChatProvider
// ---------------------------------------------------------------------------

function fakeProvider(payload: unknown): ChatProvider & { requests: ChatRequest[] } {
  const requests: ChatRequest[] = [];
  return {
    name: "anthropic",
    model: "fake",
    requests,
    async chat(request: ChatRequest): Promise<ChatResponse> {
      requests.push(request);
      return { text: typeof payload === "string" ? payload : JSON.stringify(payload), toolCalls: [] };
    },
  };
}

function inferencePayload(overrides: Record<string, unknown> = {}) {
  return {
    atp: { can_pay_partial: 0.6, cannot_pay: 0.4 },
    wtp: { willing: 0.7, hesitant: 0.3 },
    trust: { medium: 1 },
    cooperation: { cooperative: 1 },
    urgency: { medium: 1 },
    phase: { discovery: 1 },
    strong_signal: false,
    intent: "wants_settlement",
    intent_confidence: 0.9,
    exit_hint: null,
    ...overrides,
  };
}

describe("MicroStateEngine.inferTurn", () => {
  it("parses beliefs, intent, and confidence from the provider JSON", async () => {
    const provider = fakeProvider(inferencePayload());
    const engine = new MicroStateEngine(provider);
    const result = await engine.inferTurn({
      text: "Can I settle for less?",
      specState: "intent_discovery",
      prior: null,
      firstTurn: false,
    });
    expect(result.intent).toBe("wants_settlement");
    expect(result.intentConfidence).toBeCloseTo(0.9);
    expect(result.microState.probability("wtp", "willing")).toBeCloseTo(0.7);
    expect(result.exitHint).toBeNull();
    expect(result.entry).toBeNull(); // not the first turn
    // The inference goes through the ChatProvider, not Ollama directly.
    expect(provider.requests).toHaveLength(1);
    expect(provider.requests[0].messages[0].content).toContain("infer_micro_state_signal");
  });

  it("yields the entry-routing decision on the first turn", async () => {
    const provider = fakeProvider(
      inferencePayload({
        intent: "hardship",
        entry: "hardship_understanding",
        entry_rationale: "Borrower mentions job loss.",
      }),
    );
    const engine = new MicroStateEngine(provider);
    const result = await engine.inferTurn({
      text: "I lost my job recently",
      specState: "unrouted",
      prior: null,
      firstTurn: true,
    });
    expect(result.entry).toBe("hardship_understanding");
    expect(result.entryRationale).toBe("Borrower mentions job loss.");
  });

  it("parses the entry-routing JSON from fenced/prose-wrapped output", async () => {
    const provider = fakeProvider(
      `Sure! \`\`\`json\n${JSON.stringify(
        inferencePayload({ entry: "intent_discovery", entry_rationale: "No hardship signal." }),
      )}\n\`\`\``,
    );
    const engine = new MicroStateEngine(provider);
    const result = await engine.inferTurn({
      text: "Hi, what is this about?",
      specState: "unrouted",
      prior: null,
      firstTurn: true,
    });
    expect(result.entry).toBe("intent_discovery");
  });

  it("falls back safely on invalid intent / confidence / entry / exit hint", async () => {
    const provider = fakeProvider(
      inferencePayload({
        intent: "angry",
        intent_confidence: 42,
        entry: "negotiation",
        exit_hint: "rage_quit",
      }),
    );
    const engine = new MicroStateEngine(provider);
    const result = await engine.inferTurn({
      text: "...",
      specState: "unrouted",
      prior: null,
      firstTurn: true,
    });
    expect(result.intent).toBe("unclear");
    expect(result.intentConfidence).toBe(0);
    expect(result.entry).toBeNull();
    expect(result.exitHint).toBeNull();
  });

  it("parses a valid exit hint", async () => {
    const provider = fakeProvider(inferencePayload({ exit_hint: "already_paid" }));
    const engine = new MicroStateEngine(provider);
    const result = await engine.inferTurn({
      text: "I already paid this last week",
      specState: "negotiation",
      prior: null,
      firstTurn: false,
    });
    expect(result.exitHint).toBe("already_paid");
  });

  it("smooths the new likelihood against the prior belief", async () => {
    const prior = ProbabilisticMicroState.fromLikelihoods({
      atp: { cannot_pay: 1 },
      wtp: { refusing: 1 },
      trust: { low: 1 },
      cooperation: { evasive: 1 },
      urgency: { low: 1 },
      phase: { discovery: 1 },
    });
    const provider = fakeProvider(inferencePayload());
    const engine = new MicroStateEngine(provider);
    const result = await engine.inferTurn({
      text: "Okay, maybe I can pay something",
      specState: "intent_discovery",
      prior,
      firstTurn: false,
    });
    // alpha 0.6: posterior willing = 0.6*0 + 0.4*0.7 = 0.28
    expect(result.microState.probability("wtp", "willing")).toBeCloseTo(0.28);
    expect(result.microState.probability("wtp", "refusing")).toBeCloseTo(0.6);
  });

  it("round-trips through the persisted snapshot", async () => {
    const provider = fakeProvider(inferencePayload());
    const engine = new MicroStateEngine(provider);
    const result = await engine.inferTurn({
      text: "hello",
      specState: "unrouted",
      prior: null,
      firstTurn: true,
    });
    const snapshot = JSON.parse(JSON.stringify(result.microState.toSnapshot()));
    const restored = ProbabilisticMicroState.fromSnapshot(snapshot);
    expect(restored.probability("wtp", "willing")).toBeCloseTo(0.7);
    expect(restored.meta?.confidence).toBeCloseTo(result.microState.meta!.confidence);
  });
});
