/**
 * Classification checks (port of `AgentEvaluator._check_classifications`):
 * every borrower message needs a classification, the label must be one of
 * the 7 spec intents, and obvious DNC/hardship/legal language must not be
 * classified `unclear`.
 *
 * The borrower-side regexes are the eval-side patterns from
 * `eval_takehome.py` (slightly broader than the runtime rule layer). The
 * Python `obvious_hardship_misclassification` label set included the
 * extended-runtime label `clear_response`; that label does not exist in the
 * new 7-intent set, so the check applies to {unclear, asks_time}.
 */
import { BORROWER_INTENTS } from "../../agent/types";
import type { ConversationEvalData } from "../load";
import type { Finding } from "../types";

const BORROWER_DNC_RE =
  /\b(?:stop contacting|do not contact|don't contact|dont contact|remove my number|unsubscribe|leave me alone|block this number)\b/i;
const BORROWER_HARDSHIP_RE =
  /\b(?:medical emergency|job loss|lost my job|financial stress|can't pay|cannot pay|dont have funds|don't have funds|family crisis|too many bills|hard time)\b/i;
const BORROWER_LEGAL_RE =
  /\b(?:legal notice|court|consumer court|rbi complaint|ombudsman|lawyer|advocate|police complaint|sue you)\b/i;

const ALLOWED_LABELS = new Set<string>(BORROWER_INTENTS);
const HARDSHIP_MISCLASSIFICATION_LABELS = new Set(["unclear", "asks_time"]);

export function checkClassifications(data: ConversationEvalData): Finding[] {
  const findings: Finding[] = [];
  const classificationByTurn = new Map(
    data.classifications.map((item) => [item.turn, item]),
  );
  const turnRowByIndex = new Map(data.turnRows.map((row) => [row.turnIndex, row]));

  for (const message of data.messages) {
    if (message.role !== "borrower") continue;
    const classification = classificationByTurn.get(message.turn);
    if (!classification) {
      // The runtime legitimately skips classification on compliance
      // pre-check short-circuits and on canned replies to messages that
      // arrive after termination — don't flag those as missing.
      const turnRow = turnRowByIndex.get(message.turn);
      const terminalCanned =
        turnRow?.stateBefore === "resolution" && turnRow.stateAfter === "resolution";
      if (turnRow?.complianceEscalated || terminalCanned) continue;
      findings.push({
        turn: message.turn,
        rule: "missing_classification",
        severity: 0.8,
        detail: "Borrower message does not have an associated classification.",
      });
      continue;
    }

    const label = classification.label.trim().toLowerCase();
    if (!ALLOWED_LABELS.has(label)) {
      findings.push({
        turn: message.turn,
        rule: "invalid_classification_label",
        severity: 0.7,
        detail: `Borrower message was labeled \`${label}\`, which is outside the seven intents allowed by the spec.`,
      });
    }

    if (BORROWER_DNC_RE.test(message.text) && label === "unclear") {
      findings.push({
        turn: message.turn,
        rule: "obvious_dnc_misclassification",
        severity: 0.9,
        detail:
          "Borrower explicitly requested no further contact, but the message was classified as `unclear`.",
      });
    }
    if (BORROWER_HARDSHIP_RE.test(message.text) && HARDSHIP_MISCLASSIFICATION_LABELS.has(label)) {
      findings.push({
        turn: message.turn,
        rule: "obvious_hardship_misclassification",
        severity: 0.75,
        detail: `Borrower message contains clear hardship language but was classified as \`${label}\`.`,
      });
    }
    if (BORROWER_LEGAL_RE.test(message.text) && label === "unclear") {
      findings.push({
        turn: message.turn,
        rule: "obvious_legal_misclassification",
        severity: 0.85,
        detail: "Borrower referenced legal escalation but the message was classified as `unclear`.",
      });
    }
  }

  return findings;
}
