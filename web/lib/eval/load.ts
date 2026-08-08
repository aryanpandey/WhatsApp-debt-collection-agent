/**
 * Loads a recorded conversation from the local DB into the flat structures
 * the eval checks run against (the TS analogue of the Python evaluator's
 * `load_conversations_from_sqlite` + `evaluate(conversation)` input dict).
 *
 * Also reconstructs the per-turn disposition timeline. Dispositions are not
 * stored per turn, so they are inferred deterministically from the turn
 * record (compliance result, classification exit hint, tool effects, system
 * event type, end-of-ladder intent). The inference order mirrors the
 * orchestrator's own precedence.
 */
import { asc, eq } from "drizzle-orm";
import type { Db } from "../db/client";
import { getBorrowerProfile } from "../db/queries";
import { conversationTurns } from "../db/schema";
import type { Disposition, ToolCallRecord } from "../agent/types";

export interface EvalMessage {
  turn: number;
  role: "borrower" | "agent";
  text: string;
  timestamp: string;
}

export interface EvalClassification {
  turn: number;
  label: string;
  confidence: string | null;
}

export interface EvalTransition {
  turn: number;
  fromState: string;
  toState: string;
  /** Inferred disposition in effect AFTER this turn (null while active). */
  disposition: Disposition | null;
}

export interface EvalToolCall extends ToolCallRecord {
  turn: number;
}

export interface EvalMetadata {
  language: string | null;
  pos: number | null;
  tos: number | null;
  settlementFloor: number | null;
  /** Quotable amounts sourced from the loan record (POS/TOS/settlement/plans). */
  permissibleAmounts: number[];
}

/** Raw per-turn view, kept for the showcase exporter's transcript rendering. */
export interface EvalTurnRow {
  turnIndex: number;
  timestamp: string;
  inboundType: string;
  inboundText: string | null;
  stateBefore: string;
  stateAfter: string;
  outboundMessage: string | null;
  toolCalls: ToolCallRecord[];
  /** Turn was a compliance pre-check short-circuit (no classification is run). */
  complianceEscalated: boolean;
}

export interface ConversationEvalData {
  conversationId: string;
  messages: EvalMessage[];
  classifications: EvalClassification[];
  transitions: EvalTransition[];
  toolCalls: EvalToolCall[];
  metadata: EvalMetadata;
  stateTrajectory: string[];
  turnRows: EvalTurnRow[];
}

/** Whether a recorded tool call executed successfully (no error result). */
export function toolCallSucceeded(call: ToolCallRecord): boolean {
  return !(
    call.result &&
    typeof call.result === "object" &&
    "error" in (call.result as Record<string, unknown>)
  );
}

function parseJson<T>(raw: string | null): T | null {
  if (!raw) return null;
  try {
    return JSON.parse(raw) as T;
  } catch {
    return null;
  }
}

interface TurnContext {
  inboundType: string;
  payload: Record<string, unknown>;
  classification: { intent?: string; exit_hint?: string | null } | null;
  compliance: { requiresEscalation?: boolean } | null;
  calls: ToolCallRecord[];
  stateBefore: string;
  stateAfter: string;
}

/**
 * Infer the disposition in effect after a turn. Only turns landing in
 * `resolution` can set one; leaving resolution means the conversation is
 * active again (dormant wake-up clears it).
 */
export function inferDispositionAfterTurn(
  turn: TurnContext,
  priorDisposition: Disposition | null,
): Disposition | null {
  if (turn.stateAfter !== "resolution") return null;
  if (turn.stateBefore === "resolution") return priorDisposition;

  if (turn.compliance?.requiresEscalation) return "escalated";
  // Exit hints into resolution are always escalations ("already paid" routes
  // to commitment instead, so it never reaches this branch).
  if (turn.classification?.exit_hint) return "escalated";

  for (const call of turn.calls) {
    if (!toolCallSucceeded(call)) continue;
    if (call.name === "escalate_to_human") return "escalated";
    if (call.name === "record_payment_commitment" && call.arguments.payment_received === true) {
      return "paid_closed";
    }
  }

  if (turn.inboundType === "system_event") {
    const eventType = turn.payload.event_type;
    if (eventType === "timeout") return "dormant";
    if (eventType === "payment_received") return "paid_closed";
    if (eventType === "zcm_timeout") return "escalated";
    return priorDisposition;
  }

  // End-of-ladder routing into resolution: refusal character decides.
  if (turn.classification?.intent === "refuses") return "escalated";
  return "dormant";
}

function round2(value: number): number {
  return Math.round(value * 100) / 100;
}

/** Load one conversation's eval input; throws when no turns are recorded. */
export function loadConversationData(
  db: Db,
  conversationId: string,
): ConversationEvalData {
  const rows = db
    .select()
    .from(conversationTurns)
    .where(eq(conversationTurns.conversationId, conversationId))
    .orderBy(asc(conversationTurns.turnIndex), asc(conversationTurns.id))
    .all();
  if (rows.length === 0) {
    throw new Error(`No turns recorded for conversation '${conversationId}'.`);
  }

  const profile = getBorrowerProfile(db, conversationId);

  const messages: EvalMessage[] = [];
  const classifications: EvalClassification[] = [];
  const transitions: EvalTransition[] = [];
  const toolCalls: EvalToolCall[] = [];
  const turnRows: EvalTurnRow[] = [];

  let disposition: Disposition | null = null;
  for (const row of rows) {
    const turn = row.turnIndex;
    const payload = parseJson<Record<string, unknown>>(row.inboundPayloadJson) ?? {};
    const classification = parseJson<{
      intent?: string;
      confidence?: string;
      exit_hint?: string | null;
    }>(row.classificationJson);
    const compliance = parseJson<{ requiresEscalation?: boolean }>(row.complianceJson);
    const calls = parseJson<ToolCallRecord[]>(row.toolCallsJson) ?? [];

    const inboundText =
      row.inboundType === "borrower_message" && typeof payload.text === "string"
        ? payload.text
        : null;
    if (inboundText !== null) {
      messages.push({ turn, role: "borrower", text: inboundText, timestamp: row.timestamp });
    }
    if (row.outboundMessage) {
      messages.push({ turn, role: "agent", text: row.outboundMessage, timestamp: row.timestamp });
    }
    if (classification?.intent) {
      classifications.push({
        turn,
        label: classification.intent,
        confidence: classification.confidence ?? null,
      });
    }

    disposition = inferDispositionAfterTurn(
      {
        inboundType: row.inboundType,
        payload,
        classification,
        compliance,
        calls,
        stateBefore: row.stateBefore,
        stateAfter: row.stateAfter,
      },
      disposition,
    );
    transitions.push({
      turn,
      fromState: row.stateBefore,
      toState: row.stateAfter,
      disposition,
    });
    for (const call of calls) toolCalls.push({ ...call, turn });

    turnRows.push({
      turnIndex: turn,
      timestamp: row.timestamp,
      inboundType: row.inboundType,
      inboundText,
      stateBefore: row.stateBefore,
      stateAfter: row.stateAfter,
      outboundMessage: row.outboundMessage,
      toolCalls: calls,
      complianceEscalated: compliance?.requiresEscalation === true,
    });
  }

  const rawTrajectory = [rows[0].stateBefore, ...rows.map((row) => row.stateAfter)];
  const stateTrajectory = rawTrajectory.filter(
    (state, index) => index === 0 || state !== rawTrajectory[index - 1],
  );

  const permissibleAmounts = profile
    ? [
        profile.pos,
        profile.tos,
        profile.loan.settlementAmount,
        ...profile.loan.planStructures.flatMap((plan) => [
          ...plan.installmentAmounts,
          plan.installmentAmounts.reduce((sum, value) => sum + value, 0),
        ]),
      ].map(round2)
    : [];

  return {
    conversationId,
    messages,
    classifications,
    transitions,
    toolCalls,
    metadata: {
      language: profile?.preferredLanguage ?? null,
      pos: profile?.pos ?? null,
      tos: profile?.tos ?? null,
      settlementFloor: profile?.settlementFloor ?? null,
      permissibleAmounts: [...new Set(permissibleAmounts)],
    },
    stateTrajectory,
    turnRows,
  };
}
