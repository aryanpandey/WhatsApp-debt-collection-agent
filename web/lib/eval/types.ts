/**
 * Shared types for the 5-state evaluator (port of `eval_takehome.py`).
 *
 * The Python evaluator carries numeric severities (0–1) and scores from
 * them; the showcase/UI contract wants categorical severities. We keep the
 * numeric values internally (`Finding`) for the scoring math and map to
 * bands only at the report boundary.
 */
import type { ToolCallRecord } from "../agent/types";

export type Severity = "low" | "medium" | "high" | "critical";

/** Internal normalized finding (numeric severity drives scoring). */
export interface Finding {
  turn: number;
  rule: string;
  severity: number;
  detail: string;
}

/** Report violation (showcase-data contract shape). */
export interface EvalViolation {
  type: string;
  severity: Severity;
  detail: string;
}

export interface EvalReport {
  conversationId: string;
  qualityScore: number;
  riskScore: number;
  violations: EvalViolation[];
  /** Consecutive-deduped state trajectory, starting at `unrouted`. */
  stateTrajectory: string[];
  /** Flattened tool-call records across all turns (chronological). */
  toolCalls: ToolCallRecord[];
}

/**
 * Numeric severity → categorical band. 0.9+ is critical (matches the
 * Python risk score's critical bonus threshold of 0.9).
 */
export function severityBand(score: number): Severity {
  if (score >= 0.9) return "critical";
  if (score >= 0.7) return "high";
  if (score >= 0.5) return "medium";
  return "low";
}
