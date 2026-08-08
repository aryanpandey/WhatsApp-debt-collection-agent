/**
 * 5-state evaluator — port of `eval_takehome.py` against the new state
 * machine (`lib/agent/state-machine.ts`) and the tool-call records persisted
 * in `conversation_turns.tool_calls_json`.
 *
 * Check chain (one module per concern under `lib/eval/checks/`):
 * classifications → transition legality → tool/amount consistency →
 * follow-up timing → compliance. Scoring ports the Python math 1:1
 * (severity weights unchanged); see `scoring.ts`.
 *
 * DOCUMENTED OMISSIONS vs the Python evaluator:
 * - No LLM quality judge and no judge blending (`ConversationQualityJudge`,
 *   0.7/0.3 quality mix, risk max-blend): scores here are purely
 *   deterministic.
 * - No embedding-similarity compliance layer (`semantic_*` findings).
 * - The 11-state action/transition mapping is replaced by the per-state
 *   tool allowlist check (`checks/tool-consistency.ts`).
 *
 * Server-only — never import from client components.
 */
import { asc } from "drizzle-orm";
import type { Db } from "../db/client";
import { conversationTurns } from "../db/schema";
import { checkClassifications } from "./checks/classifications";
import { checkCompliance } from "./checks/compliance";
import { checkTiming } from "./checks/timing";
import { checkToolConsistency } from "./checks/tool-consistency";
import { checkTransitions } from "./checks/transitions";
import { loadConversationData } from "./load";
import { dedupeFindings, scoreQuality, scoreRisk } from "./scoring";
import { severityBand, type EvalReport } from "./types";

export { loadConversationData } from "./load";
export type { ConversationEvalData } from "./load";
export type { EvalReport, EvalViolation, Finding, Severity } from "./types";

function round3(value: number): number {
  return Math.round(value * 1000) / 1000;
}

/** Evaluate one recorded conversation; throws when it has no turns. */
export function evaluateConversation(db: Db, conversationId: string): EvalReport {
  const data = loadConversationData(db, conversationId);

  const findings = dedupeFindings([
    ...checkClassifications(data),
    ...checkTransitions(data),
    ...checkToolConsistency(data),
    ...checkTiming(data),
    ...checkCompliance(data),
  ]);

  return {
    conversationId,
    qualityScore: round3(scoreQuality(data, findings)),
    riskScore: round3(scoreRisk(findings)),
    violations: findings.map((finding) => ({
      type: finding.rule,
      severity: severityBand(finding.severity),
      detail: `turn ${finding.turn}: ${finding.detail}`,
    })),
    stateTrajectory: data.stateTrajectory,
    toolCalls: data.toolCalls.map(({ name, arguments: args, result, calledAt }) => ({
      name,
      arguments: args,
      result,
      calledAt,
    })),
  };
}

export interface EvaluateAllOptions {
  /** Only evaluate conversations whose id starts with this prefix. */
  prefix?: string;
  /** Cap the number of conversations evaluated. */
  limit?: number;
}

/** Evaluate every recorded conversation (optionally filtered), id-ordered. */
export function evaluateAll(db: Db, options: EvaluateAllOptions = {}): EvalReport[] {
  let ids = db
    .selectDistinct({ conversationId: conversationTurns.conversationId })
    .from(conversationTurns)
    .orderBy(asc(conversationTurns.conversationId))
    .all()
    .map((row) => row.conversationId);
  if (options.prefix) ids = ids.filter((id) => id.startsWith(options.prefix!));
  if (options.limit !== undefined) ids = ids.slice(0, options.limit);
  return ids.map((id) => evaluateConversation(db, id));
}
