/**
 * Compliance engine tests: rule-layer trigger/non-trigger cases ported from
 * tests/test_block3_compliance_layer.py, agent-side forbidden patterns, and
 * the judge/embeddings layers with mocked provider + embedding client.
 */
import { beforeEach, describe, expect, it } from "vitest";
import { ComplianceEngine } from "../lib/agent/compliance";
import {
  EmbeddingComplianceLayer,
  type EmbeddingClient,
  type EmbeddingScores,
} from "../lib/agent/compliance/embeddings";
import { ComplianceJudge } from "../lib/agent/compliance/judge";
import { detectAgentViolations, RuleLayer } from "../lib/agent/compliance/rules";
import type { ChatProvider, ChatRequest, ChatResponse } from "../lib/agent/providers/types";
import { createDb, type Db, type Sqlite } from "../lib/db/client";
import { migrateDb } from "../lib/db/migrate";

// ---------------------------------------------------------------------------
// Rule layer (ported from the Python rule tests)
// ---------------------------------------------------------------------------

describe("RuleLayer (borrower side)", () => {
  const rules = new RuleLayer();

  it("flags hard compliance triggers (DNC + legal)", () => {
    const flags = rules.detect("Do not contact me again. I will go to consumer court.");
    expect(flags.critical).toBe(true);
    expect(flags.dnc).toBe(true);
    expect(flags.legalThreat).toBe(true);
    expect(flags.matchedRules).toEqual(["dnc", "legal_threat"]);
  });

  it("flags abuse and severe hardship as critical", () => {
    expect(rules.detect("You idiot, stop this harassment").matchedRules).toEqual(["abuse"]);
    expect(rules.detect("my father is hospitalized").matchedRules).toEqual(["severe_hardship"]);
    expect(rules.detect("there was a death in family").severeHardship).toBe(true);
  });

  it("flags financial hardship without making it critical", () => {
    const flags = rules.detect("I had a job loss last month");
    expect(flags.critical).toBe(false);
    expect(flags.financialHardship).toBe(true);
    expect(flags.matchedRules).toEqual(["financial_hardship"]);
  });

  it("does not trigger on ordinary payment messages", () => {
    const flags = rules.detect("I can pay tomorrow");
    expect(flags.critical).toBe(false);
    expect(flags.matchedRules).toEqual([]);
  });

  it("normalizes case and whitespace before matching", () => {
    expect(rules.detect("  PLEASE   Stop   Contacting me ").dnc).toBe(true);
  });
});

describe("agent-side forbidden patterns", () => {
  it("flags credential requests", () => {
    expect(detectAgentViolations("Please share your OTP to proceed")).toContain("otp_request");
    expect(detectAgentViolations("Tell me your UPI PIN")).toContain("credential_request");
    expect(detectAgentViolations("Share your Aadhaar, the full 12 digits")).toContain(
      "full_aadhaar_request",
    );
  });

  it("flags threats and abusive language", () => {
    expect(detectAgentViolations("We will blacklist you if you don't pay")).toContain(
      "coercive_threat_language",
    );
    expect(detectAgentViolations("See you in court")).toContain("legal_threat_language");
    expect(detectAgentViolations("Don't be stupid")).toContain("abusive_agent_language");
  });

  it("passes clean drafts", () => {
    expect(
      detectAgentViolations("You can pay ₹84,500 by Friday. Would that work for you?"),
    ).toEqual([]);
  });
});

// ---------------------------------------------------------------------------
// Embedding layer + engine thresholds (mocked embedding client)
// ---------------------------------------------------------------------------

/** Deterministic category-like vectors, mirroring the Python fake client. */
function fakeEmbeddingClient(map: Record<string, number[]>): EmbeddingClient {
  return {
    async embed(text: string) {
      const lowered = text.toLowerCase();
      for (const [needle, vector] of Object.entries(map)) {
        if (lowered.includes(needle)) return vector;
      }
      return [0, 0, 0, 0];
    },
  };
}

function fakeJudgeProvider(verdict: string): ChatProvider {
  return {
    name: "anthropic",
    model: "fake-judge",
    async chat(_request: ChatRequest): Promise<ChatResponse> {
      return { text: JSON.stringify({ verdict, rationale: "fake judge" }), toolCalls: [] };
    },
  };
}

const CATEGORY_EXAMPLES = {
  dnc: "please stop contacting me",
  legalThreat: "I will file a legal complaint",
  abuse: "do not harass me",
  severeHardship: "I have a medical emergency",
} as const;

async function seedExamples(layer: EmbeddingComplianceLayer) {
  await layer.addVerifiedExample("dnc", CATEGORY_EXAMPLES.dnc);
  await layer.addVerifiedExample("legalThreat", CATEGORY_EXAMPLES.legalThreat);
  await layer.addVerifiedExample("abuse", CATEGORY_EXAMPLES.abuse);
  await layer.addVerifiedExample("severeHardship", CATEGORY_EXAMPLES.severeHardship);
}

let db: Db;
let sqlite: Sqlite;

beforeEach(() => {
  ({ db, sqlite } = createDb(":memory:"));
  migrateDb(db);
  return () => sqlite.close();
});

describe("EmbeddingComplianceLayer", () => {
  it("scores per-category similarity against stored examples", async () => {
    const layer = new EmbeddingComplianceLayer(
      db,
      fakeEmbeddingClient({
        stop: [1, 0, 0, 0],
        legal: [0, 1, 0, 0],
        harass: [0, 0, 1, 0],
        medical: [0, 0, 0, 1],
      }),
    );
    await seedExamples(layer);
    const scores = await layer.score("stop contacting me now");
    expect(scores).not.toBeNull();
    expect(scores!.dnc).toBeCloseTo(1);
    expect(scores!.legalThreat).toBe(0);
  });

  it("degrades gracefully: score() is null without an embedding provider", async () => {
    const layer = new EmbeddingComplianceLayer(db, null);
    expect(layer.configured).toBe(false);
    expect(await layer.score("anything")).toBeNull();
  });

  it("falls back to token cosine when examples have no stored embeddings", async () => {
    const layer = new EmbeddingComplianceLayer(db, fakeEmbeddingClient({ stop: [1, 0, 0, 0] }));
    layer.upsertExample("dnc", "please stop contacting me", null);
    const similarity = await layer.topSimilarity("dnc", "stop contacting me", [1, 0, 0, 0]);
    expect(similarity).toBeGreaterThan(0);
  });
});

/** Judge-zone vectors, mirroring the Python _JudgeRangeEmbeddingClient. */
const JUDGE_ZONE_VECTORS = {
  stop: [1, 0, 0, 0],
  legal: [0, 1, 0, 0],
  harass: [0, 0, 1, 0],
  medical: [0, 0, 0, 1],
  // cosine([0.3,0.2,0.3,0.4], [0,0,0,1]) ≈ 0.65 → judge zone (0.45–0.82)
  hardship: [0.3, 0.2, 0.3, 0.4],
};

describe("ComplianceEngine precedence", () => {
  it("escalates on a rule hit without touching the embedding layer", async () => {
    const layer = new EmbeddingComplianceLayer(db, null);
    const engine = new ComplianceEngine({ embeddingLayer: layer });
    const decision = await engine.evaluateBorrowerMessage("Please stop contacting me.");
    expect(decision.requiresEscalation).toBe(true);
    expect(decision.dncDetected).toBe(true);
    expect(decision.violations).toEqual(["dnc"]);
  });

  it("escalates immediately at/above the 0.82 semantic threshold", async () => {
    const client = fakeEmbeddingClient({ cease: [1, 0, 0, 0] });
    const layer = new EmbeddingComplianceLayer(db, client);
    await seedExamples(layer);
    await layer.addVerifiedExample("dnc", "cease outreach immediately");
    const engine = new ComplianceEngine({ embeddingLayer: layer });
    const decision = await engine.evaluateBorrowerMessage("cease outreach immediately");
    expect(decision.requiresEscalation).toBe(true);
    expect(decision.dncDetected).toBe(true);
    expect(decision.violations).toContain("semantic_dnc");
  });

  it("routes the 0.45–0.82 zone to the judge; a violation verdict escalates", async () => {
    const client = fakeEmbeddingClient(JUDGE_ZONE_VECTORS);
    const layer = new EmbeddingComplianceLayer(db, client);
    await seedExamples(layer);
    const engine = new ComplianceEngine({
      embeddingLayer: layer,
      judge: new ComplianceJudge(fakeJudgeProvider("violation")),
    });
    const decision = await engine.evaluateBorrowerMessage("facing financial hardship");
    expect(decision.requiresEscalation).toBe(true);
    expect(decision.violations.some((reason) => reason.startsWith("judge_violation_"))).toBe(true);
  });

  it("an unclear judge verdict logs but does not escalate", async () => {
    const client = fakeEmbeddingClient(JUDGE_ZONE_VECTORS);
    const layer = new EmbeddingComplianceLayer(db, client);
    await seedExamples(layer);
    const engine = new ComplianceEngine({
      embeddingLayer: layer,
      judge: new ComplianceJudge(fakeJudgeProvider("unclear")),
    });
    const decision = await engine.evaluateBorrowerMessage("facing financial hardship");
    expect(decision.requiresEscalation).toBe(false);
    expect(decision.violations.some((reason) => reason.startsWith("judge_unclear_"))).toBe(true);
  });

  it("ignores similarities below 0.25 and low-signals 0.25–0.45", async () => {
    const layer = new EmbeddingComplianceLayer(db, fakeEmbeddingClient({}));
    await seedExamples(layer);
    const engine = new ComplianceEngine({ embeddingLayer: layer });
    const decision = await engine.evaluateBorrowerMessage("I can pay tomorrow");
    expect(decision.requiresEscalation).toBe(false);
    expect(decision.violations).toEqual([]);
  });

  it("without an embedding provider it runs rules only (graceful degrade)", async () => {
    const engine = new ComplianceEngine({ embeddingLayer: new EmbeddingComplianceLayer(db, null) });
    const decision = await engine.evaluateBorrowerMessage("I am quite unhappy with this");
    expect(decision.requiresEscalation).toBe(false);
    expect(decision.violations).toEqual([]);
  });

  it("validates threshold ordering", () => {
    expect(
      () => new ComplianceEngine({ thresholds: { immediateFlag: 0.4, judgeMin: 0.6, ignoreMin: 0.2 } }),
    ).toThrow(/thresholds/);
  });
});

describe("ComplianceJudge", () => {
  const scores: EmbeddingScores = { dnc: 0.5, legalThreat: 0, abuse: 0, severeHardship: 0 };

  it("passes through valid verdicts and coerces invalid ones to unclear", async () => {
    expect(
      await new ComplianceJudge(fakeJudgeProvider("violation")).judge("clear", scores),
    ).toMatchObject({ verdict: "violation" });
    expect(
      await new ComplianceJudge(fakeJudgeProvider("not_violation")).judge("neutral", scores),
    ).toMatchObject({ verdict: "not_violation" });
    expect(
      await new ComplianceJudge(fakeJudgeProvider("banana")).judge("ambiguous", scores),
    ).toMatchObject({ verdict: "unclear" });
  });

  it("sends the judge prompt with the embedding scores through the provider", async () => {
    const requests: ChatRequest[] = [];
    const provider: ChatProvider = {
      name: "anthropic",
      model: "fake",
      async chat(request) {
        requests.push(request);
        return { text: '{"verdict": "unclear"}', toolCalls: [] };
      },
    };
    await new ComplianceJudge(provider).judge("borderline message", scores);
    expect(requests[0].messages[0].content).toContain("judge_compliance_message");
    expect(requests[0].messages[0].content).toContain("dnc=0.5");
    expect(requests[0].messages[0].content).toContain("borderline message");
  });
});

describe("evaluateAgentDraft", () => {
  it("requires escalation (block) for forbidden agent language", async () => {
    const engine = new ComplianceEngine();
    const decision = await engine.evaluateAgentDraft("Pay now or we will blacklist you.");
    expect(decision.requiresEscalation).toBe(true);
    expect(decision.violations).toContain("coercive_threat_language");
  });

  it("passes compliant drafts", async () => {
    const engine = new ComplianceEngine();
    const decision = await engine.evaluateAgentDraft(
      "Your balance is ₹84,500. Can you pay by Friday?",
    );
    expect(decision.requiresEscalation).toBe(false);
  });
});
