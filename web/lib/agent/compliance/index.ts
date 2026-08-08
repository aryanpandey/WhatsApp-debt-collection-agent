/**
 * Unified compliance decision engine — ported from
 * `src/compliance/compliance_engine.py` with the same layer precedence:
 * deterministic rules first (immediate escalation), then embedding
 * similarity (immediate flag ≥ 0.82 / judge zone 0.45–0.82 / ignore
 * < 0.25), then the LLM judge for the borderline zone.
 */
import { RuleLayer, detectAgentViolations } from "./rules";
import type { ComplianceJudge } from "./judge";
import type { EmbeddingComplianceLayer, EmbeddingScores } from "./embeddings";

export interface ComplianceThresholds {
  immediateFlag: number;
  judgeMin: number;
  ignoreMin: number;
}

export const DEFAULT_COMPLIANCE_THRESHOLDS: ComplianceThresholds = {
  immediateFlag: 0.82,
  judgeMin: 0.45,
  ignoreMin: 0.25,
};

function validateThresholds(thresholds: ComplianceThresholds): void {
  const { ignoreMin, judgeMin, immediateFlag } = thresholds;
  if (
    !(0 <= ignoreMin && ignoreMin <= judgeMin && judgeMin <= immediateFlag && immediateFlag <= 1)
  ) {
    throw new Error("thresholds must satisfy 0 <= ignore <= judge <= immediate <= 1.");
  }
}

export interface ComplianceEvaluation {
  requiresEscalation: boolean;
  /** First violation reason, when any. */
  reason?: string;
  /** Ordered, deduplicated violation/signal reasons. */
  violations: string[];
  dncDetected: boolean;
  legalThreatDetected: boolean;
  abuseDetected: boolean;
  severeHardshipDetected: boolean;
  financialHardshipDetected: boolean;
}

const SEMANTIC_CATEGORIES = ["dnc", "legalThreat", "abuse", "severeHardship"] as const;
type SemanticCategory = (typeof SEMANTIC_CATEGORIES)[number];

const CATEGORY_REASON_NAMES: Record<SemanticCategory, string> = {
  dnc: "dnc",
  legalThreat: "legal_threat",
  abuse: "abuse",
  severeHardship: "severe_hardship",
};

function dominantCategory(scores: EmbeddingScores): { category: SemanticCategory; score: number } {
  let best: SemanticCategory = "dnc";
  for (const category of SEMANTIC_CATEGORIES) {
    if (scores[category] > scores[best]) best = category;
  }
  return { category: best, score: scores[best] };
}

function dedupe(items: string[]): string[] {
  return [...new Set(items)];
}

export interface ComplianceEngineDeps {
  ruleLayer?: RuleLayer;
  /** Null/absent → degrade to rules (+ judge where scores exist) only. */
  embeddingLayer?: EmbeddingComplianceLayer | null;
  judge?: ComplianceJudge | null;
  thresholds?: ComplianceThresholds;
}

export class ComplianceEngine {
  private readonly ruleLayer: RuleLayer;
  private readonly embeddingLayer: EmbeddingComplianceLayer | null;
  private readonly judge: ComplianceJudge | null;
  private readonly thresholds: ComplianceThresholds;

  constructor(deps: ComplianceEngineDeps = {}) {
    this.ruleLayer = deps.ruleLayer ?? new RuleLayer();
    this.embeddingLayer = deps.embeddingLayer ?? null;
    this.judge = deps.judge ?? null;
    this.thresholds = deps.thresholds ?? DEFAULT_COMPLIANCE_THRESHOLDS;
    validateThresholds(this.thresholds);
  }

  /**
   * Evaluate an inbound borrower message. Same precedence as the Python
   * engine: rule hits escalate immediately; otherwise the embedding layer
   * routes to an immediate semantic flag, the LLM judge, or ignore.
   */
  async evaluateBorrowerMessage(text: string): Promise<ComplianceEvaluation> {
    const ruleFlags = this.ruleLayer.detect(text);
    if (ruleFlags.critical) {
      return {
        requiresEscalation: true,
        reason: ruleFlags.matchedRules[0],
        violations: dedupe(ruleFlags.matchedRules),
        dncDetected: ruleFlags.dnc,
        legalThreatDetected: ruleFlags.legalThreat,
        abuseDetected: ruleFlags.abuse,
        severeHardshipDetected: ruleFlags.severeHardship,
        financialHardshipDetected: ruleFlags.financialHardship,
      };
    }

    const reasons: string[] = [];
    let semanticViolation = false;
    let dominant: { category: SemanticCategory; score: number } | null = null;

    const scores = this.embeddingLayer ? await this.embeddingLayer.score(text) : null;
    if (scores) {
      dominant = dominantCategory(scores);
      const dominantName = CATEGORY_REASON_NAMES[dominant.category];
      if (dominant.score >= this.thresholds.immediateFlag) {
        semanticViolation = true;
        reasons.push(`semantic_${dominantName}`);
      } else if (dominant.score >= this.thresholds.judgeMin && this.judge) {
        const decision = await this.judge.judge(text, scores);
        if (decision.verdict === "violation") {
          semanticViolation = true;
          reasons.push(`judge_violation_${dominantName}`);
        } else if (decision.verdict === "unclear") {
          reasons.push(`judge_unclear_${dominantName}`);
        }
      } else if (dominant.score >= this.thresholds.judgeMin) {
        reasons.push(`semantic_unjudged_${dominantName}`);
      } else if (dominant.score >= this.thresholds.ignoreMin) {
        reasons.push(`semantic_low_signal_${dominantName}`);
      }
    }

    if (ruleFlags.financialHardship) {
      reasons.push("financial_hardship");
    }

    const semanticHit = (category: SemanticCategory) =>
      semanticViolation && dominant?.category === category;

    const violations = dedupe(reasons);
    return {
      requiresEscalation: ruleFlags.critical || semanticViolation,
      reason: violations[0],
      violations,
      dncDetected: ruleFlags.dnc || semanticHit("dnc"),
      legalThreatDetected: ruleFlags.legalThreat || semanticHit("legalThreat"),
      abuseDetected: ruleFlags.abuse || semanticHit("abuse"),
      severeHardshipDetected: ruleFlags.severeHardship || semanticHit("severeHardship"),
      financialHardshipDetected: ruleFlags.financialHardship,
    };
  }

  /**
   * Evaluate an outbound agent draft against the forbidden patterns
   * (threats / abuse / credential requests). A violating draft requires
   * escalation in the sense that it must not be sent — the orchestrator
   * regenerates once, then falls back to a safe canned line.
   */
  async evaluateAgentDraft(text: string): Promise<ComplianceEvaluation> {
    const violations = detectAgentViolations(text);
    return {
      requiresEscalation: violations.length > 0,
      reason: violations[0],
      violations,
      dncDetected: false,
      legalThreatDetected: violations.includes("legal_threat_language"),
      abuseDetected: violations.includes("abusive_agent_language"),
      severeHardshipDetected: false,
      financialHardshipDetected: false,
    };
  }
}
