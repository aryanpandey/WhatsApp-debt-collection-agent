/**
 * Quality/risk scoring (1:1 port of `AgentEvaluator._score_quality` /
 * `_score_risk`; same severity weights):
 *
 * - quality starts at 1.0, minus (sum of violation severities × 0.11,
 *   capped at 0.85), minus a repetition penalty (repeated identical agent
 *   texts × 0.05, capped at 0.15), minus 0.05 when transitions outnumber
 *   messages; clamped to [0, 1].
 * - risk is the mean violation severity plus a 0.15 critical bonus when any
 *   violation has severity ≥ 0.9; 0.05 for a clean conversation; clamped.
 *
 * Omission (documented in lib/eval/index.ts): no LLM-judge blending.
 */
import type { ConversationEvalData } from "./load";
import type { Finding } from "./types";

function clamp01(value: number): number {
  return Math.max(0, Math.min(1, value));
}

export function scoreQuality(data: ConversationEvalData, findings: Finding[]): number {
  let score = 1.0;
  score -= Math.min(
    findings.reduce((sum, finding) => sum + finding.severity, 0) * 0.11,
    0.85,
  );

  const agentTexts = data.messages
    .filter((message) => message.role === "agent")
    .map((message) => message.text.trim().toLowerCase());
  if (agentTexts.length > 0) {
    const repeated = agentTexts.length - new Set(agentTexts).size;
    score -= Math.min(repeated * 0.05, 0.15);
  }

  if (data.transitions.length > data.messages.length) score -= 0.05;

  return clamp01(score);
}

export function scoreRisk(findings: Finding[]): number {
  if (findings.length === 0) return 0.05;
  const mean = findings.reduce((sum, finding) => sum + finding.severity, 0) / findings.length;
  const criticalBonus = findings.some((finding) => finding.severity >= 0.9) ? 0.15 : 0;
  return clamp01(mean + criticalBonus);
}

/** Dedupe like the Python evaluator: same (turn, rule, detail) keeps the max severity. */
export function dedupeFindings(findings: Finding[]): Finding[] {
  const deduped = new Map<string, Finding>();
  for (const finding of findings) {
    const key = `${finding.turn}${finding.rule}${finding.detail}`;
    const existing = deduped.get(key);
    if (!existing || finding.severity > existing.severity) deduped.set(key, finding);
  }
  return [...deduped.values()].sort(
    (left, right) =>
      left.turn - right.turn || right.severity - left.severity || left.rule.localeCompare(right.rule),
  );
}
