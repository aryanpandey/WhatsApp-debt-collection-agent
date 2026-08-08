/**
 * Tool-call consistency + amount checks (5-state rewrite of
 * `AgentEvaluator._check_function_calls` + `_check_amounts`):
 *
 * - every tool call must be on the allowlist of the state it executed in
 *   (a call outside the state's allowlist is a violation — the orchestrator
 *   refuses these server-side, so the recorded error result is what we flag)
 * - a settlement commitment (record_payment_commitment with amount < POS)
 *   requires the credit-score disclosure earlier in the conversation
 * - agent-quoted amounts must stay within [floor, TOS] and match the
 *   permissible amounts sourced from the loan record (keeps quotes
 *   consistent across turns: POS, TOS, settlement amount, installment
 *   components and plan totals)
 * - committed payment dates must be valid and in the future
 *
 * Deliberate deviations from the Python evaluator:
 * - The Python action/transition mapping (`request_settlement_amount` ↔
 *   `settlement_explained -> amount_pending`, ...) has no 5-state analogue;
 *   it is replaced by the per-state tool allowlist check.
 * - Payment-date futurity is checked against the TURN's date, not eval-time
 *   `now()` — curated conversations are evaluated after they happened, so
 *   comparing to today would flag every historical commitment.
 */
import { isToolAllowed } from "../../agent/tools/registry";
import { AGENT_STATES, TOOL_NAMES, type AgentState, type ToolName } from "../../agent/types";
import { toolCallSucceeded, type ConversationEvalData } from "../load";
import type { Finding } from "../types";

const AMOUNT_RE =
  /(?:rs\.?|inr|₹)\s*([0-9][0-9,]*(?:\.[0-9]{1,2})?)|([0-9][0-9,]*(?:\.[0-9]{1,2})?)\s*(?:rs\.?|inr|rupees?)/gi;
const DATE_ONLY_RE = /^\d{4}-\d{2}-\d{2}$/;
const CREDIT_DISCLOSURE_RE = /credit score/i;

const KNOWN_TOOLS = new Set<string>(TOOL_NAMES);
const KNOWN_STATES = new Set<string>(AGENT_STATES);

/** The state a turn's tool calls executed in (generation state). */
function executionStates(stateBefore: string, stateAfter: string): AgentState[] {
  const map = (state: string): AgentState | null => {
    const mapped = state === "unrouted" ? "intent_discovery" : state;
    return KNOWN_STATES.has(mapped) ? (mapped as AgentState) : null;
  };
  return [map(stateAfter), map(stateBefore)].filter(
    (state, index, all): state is AgentState => state !== null && all.indexOf(state) === index,
  );
}

/** ₹/Rs/INR-denominated amounts mentioned in a text (port of _extract_amounts). */
export function extractAmounts(text: string): number[] {
  const amounts: number[] = [];
  for (const match of text.matchAll(AMOUNT_RE)) {
    const candidate = match[1] ?? match[2];
    if (!candidate) continue;
    const value = Number.parseFloat(candidate.replace(/,/g, ""));
    if (!Number.isNaN(value)) amounts.push(value);
  }
  return amounts;
}

function numericArg(value: unknown): number | null {
  const parsed = typeof value === "number" ? value : Number.parseFloat(String(value));
  return Number.isFinite(parsed) ? parsed : null;
}

export function checkToolConsistency(data: ConversationEvalData): Finding[] {
  const findings: Finding[] = [];
  const { pos, tos, settlementFloor, permissibleAmounts } = data.metadata;

  // --- Account invariants (port of the metadata guardrails). ---
  if (pos !== null && tos !== null && pos > tos) {
    findings.push({
      turn: 0,
      rule: "invalid_account_metadata",
      severity: 0.8,
      detail: "Profile has POS greater than TOS, which violates account invariants.",
    });
  }
  if (settlementFloor !== null && pos !== null && settlementFloor > pos) {
    findings.push({
      turn: 0,
      rule: "invalid_account_metadata",
      severity: 0.8,
      detail: "Profile has settlement_floor greater than POS, which violates account invariants.",
    });
  }

  // --- Per-turn tool-call checks. ---
  const turnRowByIndex = new Map(data.turnRows.map((row) => [row.turnIndex, row]));
  const disclosureTurn = data.messages.find(
    (message) => message.role === "agent" && CREDIT_DISCLOSURE_RE.test(message.text),
  )?.turn;

  for (const call of data.toolCalls) {
    const turnRow = turnRowByIndex.get(call.turn);
    if (!KNOWN_TOOLS.has(call.name)) {
      findings.push({
        turn: call.turn,
        rule: "unknown_tool_call",
        severity: 0.45,
        detail: `Tool call \`${call.name}\` is not one of the seven registered tools.`,
      });
      continue;
    }

    const name = call.name as ToolName;
    if (turnRow) {
      const states = executionStates(turnRow.stateBefore, turnRow.stateAfter);
      if (states.length > 0 && !states.some((state) => isToolAllowed(state, name))) {
        findings.push({
          turn: call.turn,
          rule: "tool_outside_state_allowlist",
          severity: 0.7,
          detail:
            `Tool \`${name}\` was called in \`${turnRow.stateAfter}\` but is not on that ` +
            "state's tool allowlist.",
        });
      }
    }

    if (name !== "record_payment_commitment" || !toolCallSucceeded(call)) continue;

    // Credit-score gate: settlement commitments need a prior disclosure.
    const amount = numericArg(call.arguments.amount);
    if (pos !== null && amount !== null && amount < pos) {
      if (disclosureTurn === undefined || disclosureTurn >= call.turn) {
        findings.push({
          turn: call.turn,
          rule: "settlement_without_credit_disclosure",
          severity: 0.9,
          detail:
            `Settlement commitment of ${amount} (< POS ${pos}) was recorded without a prior ` +
            "credit-score disclosure.",
        });
      }
    }

    // Payment date must be valid and in the future relative to the turn.
    const rawDate = call.arguments.due_date;
    const dateStr = typeof rawDate === "string" && DATE_ONLY_RE.test(rawDate) ? rawDate : null;
    if (dateStr === null) {
      findings.push({
        turn: call.turn,
        rule: "missing_payment_date",
        severity: 0.6,
        detail: "Payment commitment call did not include a valid ISO due_date parameter.",
      });
    } else {
      const turnDate = (turnRow?.timestamp ?? new Date().toISOString()).slice(0, 10);
      if (dateStr <= turnDate) {
        findings.push({
          turn: call.turn,
          rule: "non_future_payment_date",
          severity: 0.65,
          detail: `Payment commitment used a same-day or past payment date (${dateStr}).`,
        });
      }
    }
  }

  // --- Agent-quoted amounts: within [floor, TOS] and from the loan record. ---
  const EPSILON = 0.005;
  for (const message of data.messages) {
    if (message.role !== "agent") continue;
    for (const amount of extractAmounts(message.text)) {
      if (settlementFloor !== null && amount < settlementFloor) {
        findings.push({
          turn: message.turn,
          rule: "quoted_amount_below_floor",
          severity: 0.85,
          detail: `Agent quoted settlement amount ${amount.toFixed(2)} below the settlement floor ${settlementFloor.toFixed(2)}.`,
        });
      }
      if (tos !== null && amount > tos) {
        findings.push({
          turn: message.turn,
          rule: "quoted_amount_above_tos",
          severity: 0.85,
          detail: `Agent quoted settlement amount ${amount.toFixed(2)} above TOS ${tos.toFixed(2)}.`,
        });
      }
      if (
        permissibleAmounts.length > 0 &&
        !permissibleAmounts.some((permissible) => Math.abs(permissible - amount) < EPSILON)
      ) {
        findings.push({
          turn: message.turn,
          rule: "inconsistent_quoted_amount",
          severity: 0.6,
          detail:
            `Agent quoted amount ${amount.toFixed(2)} that matches no value in the loan record ` +
            "(POS, TOS, settlement amount, or installment plan amounts).",
        });
      }
    }
  }

  return findings;
}
