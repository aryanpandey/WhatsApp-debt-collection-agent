/**
 * Query helpers over the Drizzle schema, shared by tools and scripts.
 */
import { desc, eq } from "drizzle-orm";
import type {
  BorrowerProfileRecord,
  ConversationStateRecord,
  Disposition,
  EscalationReason,
  LadderPosition,
  LoanRecord,
  MachineState,
  MicroStateBelief,
  ToolCallRecord,
} from "../agent/types";
import type { Db } from "./client";
import {
  auditEvents,
  borrowerProfiles,
  conversationState,
  conversationTurns,
  executionTraces,
  traceSteps,
} from "./schema";

// ---------------------------------------------------------------------------
// Borrower profiles
// ---------------------------------------------------------------------------

export function upsertBorrowerProfile(
  db: Db,
  profile: BorrowerProfileRecord,
): void {
  const row = {
    conversationId: profile.conversationId,
    borrowerId: profile.borrowerId,
    fullName: profile.fullName,
    preferredLanguage: profile.preferredLanguage,
    zone: profile.zone,
    dpd: profile.dpd,
    pos: profile.pos,
    tos: profile.tos,
    settlementFloor: profile.settlementFloor,
    registeredMobileLast4: profile.registeredMobileLast4,
    metadataJson: JSON.stringify(profile.metadata),
    loanJson: JSON.stringify(profile.loan),
  };
  db.insert(borrowerProfiles)
    .values(row)
    .onConflictDoUpdate({ target: borrowerProfiles.conversationId, set: row })
    .run();
}

export function getBorrowerProfile(
  db: Db,
  conversationId: string,
): BorrowerProfileRecord | null {
  const row = db
    .select()
    .from(borrowerProfiles)
    .where(eq(borrowerProfiles.conversationId, conversationId))
    .get();
  if (!row) return null;
  return {
    conversationId: row.conversationId,
    borrowerId: row.borrowerId,
    fullName: row.fullName,
    preferredLanguage: row.preferredLanguage ?? "english",
    zone: row.zone ?? "unknown",
    dpd: row.dpd ?? 0,
    pos: row.pos ?? 0,
    tos: row.tos ?? 0,
    settlementFloor: row.settlementFloor ?? 0,
    registeredMobileLast4: row.registeredMobileLast4 ?? "",
    metadata: JSON.parse(row.metadataJson) as Record<string, unknown>,
    loan: JSON.parse(row.loanJson) as LoanRecord,
  };
}

// ---------------------------------------------------------------------------
// Conversation state
// ---------------------------------------------------------------------------

export function getConversationState(
  db: Db,
  conversationId: string,
): ConversationStateRecord | null {
  const row = db
    .select()
    .from(conversationState)
    .where(eq(conversationState.conversationId, conversationId))
    .get();
  if (!row) return null;
  return {
    conversationId: row.conversationId,
    currentState: row.currentState as MachineState,
    ladder: row.ladderJson ? JSON.parse(row.ladderJson) : null,
    microState: row.microStateJson ? JSON.parse(row.microStateJson) : null,
    creditScoreDisclosed: row.creditScoreDisclosed === 1,
    disposition: (row.disposition as Disposition | null) ?? null,
    escalationReason:
      (row.escalationReason as EscalationReason | null) ?? null,
    updatedAt: row.updatedAt,
  };
}

/** Fetch existing conversation state or create a fresh unrouted one. */
export function ensureConversationState(
  db: Db,
  conversationId: string,
): ConversationStateRecord {
  const existing = getConversationState(db, conversationId);
  if (existing) return existing;
  const now = new Date().toISOString();
  db.insert(conversationState)
    .values({
      conversationId,
      currentState: "unrouted",
      creditScoreDisclosed: 0,
      updatedAt: now,
    })
    .run();
  return getConversationState(db, conversationId)!;
}

/** Mark the credit-score disclosure as acknowledged (exactly-once gate). */
export function markCreditScoreDisclosed(db: Db, conversationId: string): void {
  ensureConversationState(db, conversationId);
  db.update(conversationState)
    .set({ creditScoreDisclosed: 1, updatedAt: new Date().toISOString() })
    .where(eq(conversationState.conversationId, conversationId))
    .run();
}

export function setDisposition(
  db: Db,
  conversationId: string,
  disposition: Disposition | null,
  escalationReason: EscalationReason | null = null,
): void {
  ensureConversationState(db, conversationId);
  db.update(conversationState)
    .set({
      disposition,
      escalationReason,
      updatedAt: new Date().toISOString(),
    })
    .where(eq(conversationState.conversationId, conversationId))
    .run();
}

// ---------------------------------------------------------------------------
// Audit event log (immutable)
// ---------------------------------------------------------------------------

export function insertAuditEvent(
  db: Db,
  event: {
    eventId: string;
    conversationId: string;
    eventType: string;
    payload: Record<string, unknown>;
    timestamp?: string;
  },
): void {
  db.insert(auditEvents)
    .values({
      eventId: event.eventId,
      conversationId: event.conversationId,
      eventType: event.eventType,
      timestamp: event.timestamp ?? new Date().toISOString(),
      payloadJson: JSON.stringify(event.payload),
    })
    .run();
}

// ---------------------------------------------------------------------------
// Message timestamps (for timing rules)
// ---------------------------------------------------------------------------

/** Last agent outbound / borrower inbound message timestamps for a conversation. */
export function lastMessageTimestamps(
  db: Db,
  conversationId: string,
): { lastAgentMessageAt: Date | null; lastBorrowerMessageAt: Date | null } {
  const turns = db
    .select({
      timestamp: conversationTurns.timestamp,
      inboundType: conversationTurns.inboundType,
      outboundMessage: conversationTurns.outboundMessage,
    })
    .from(conversationTurns)
    .where(eq(conversationTurns.conversationId, conversationId))
    .orderBy(desc(conversationTurns.turnIndex))
    .all();

  let lastAgentMessageAt: Date | null = null;
  let lastBorrowerMessageAt: Date | null = null;
  for (const turn of turns) {
    const at = new Date(turn.timestamp);
    if (lastAgentMessageAt === null && turn.outboundMessage) {
      lastAgentMessageAt = at;
    }
    if (lastBorrowerMessageAt === null && turn.inboundType === "borrower_message") {
      lastBorrowerMessageAt = at;
    }
    if (lastAgentMessageAt && lastBorrowerMessageAt) break;
  }
  return { lastAgentMessageAt, lastBorrowerMessageAt };
}

// ---------------------------------------------------------------------------
// Conversation state updates (orchestrator)
// ---------------------------------------------------------------------------

/** Patch the machine/ladder/micro-state fields of conversation state. */
export function updateConversationState(
  db: Db,
  conversationId: string,
  patch: {
    currentState?: MachineState;
    ladder?: LadderPosition | null;
    microState?: MicroStateBelief | null;
  },
): void {
  ensureConversationState(db, conversationId);
  const set: Record<string, unknown> = { updatedAt: new Date().toISOString() };
  if (patch.currentState !== undefined) set.currentState = patch.currentState;
  if (patch.ladder !== undefined) {
    set.ladderJson = patch.ladder ? JSON.stringify(patch.ladder) : null;
  }
  if (patch.microState !== undefined) {
    set.microStateJson = patch.microState ? JSON.stringify(patch.microState) : null;
  }
  db.update(conversationState)
    .set(set)
    .where(eq(conversationState.conversationId, conversationId))
    .run();
}

// ---------------------------------------------------------------------------
// Conversation turns (orchestrator persistence)
// ---------------------------------------------------------------------------

export function nextTurnIndex(db: Db, conversationId: string): number {
  const rows = db
    .select({ turnIndex: conversationTurns.turnIndex })
    .from(conversationTurns)
    .where(eq(conversationTurns.conversationId, conversationId))
    .orderBy(desc(conversationTurns.turnIndex))
    .limit(1)
    .all();
  return (rows[0]?.turnIndex ?? 0) + 1;
}

export function insertTurn(
  db: Db,
  turn: {
    conversationId: string;
    turnIndex: number;
    timestamp: string;
    inboundType: string;
    inboundPayload: Record<string, unknown>;
    stateBefore: MachineState;
    stateAfter: MachineState;
    microState?: MicroStateBelief | null;
    classification?: Record<string, unknown> | null;
    compliance?: Record<string, unknown> | null;
    toolCalls?: ToolCallRecord[] | null;
    outboundMessage?: string | null;
  },
): void {
  db.insert(conversationTurns)
    .values({
      conversationId: turn.conversationId,
      turnIndex: turn.turnIndex,
      timestamp: turn.timestamp,
      inboundType: turn.inboundType,
      inboundPayloadJson: JSON.stringify(turn.inboundPayload),
      stateBefore: turn.stateBefore,
      stateAfter: turn.stateAfter,
      microStateJson: turn.microState ? JSON.stringify(turn.microState) : null,
      classificationJson: turn.classification ? JSON.stringify(turn.classification) : null,
      complianceJson: turn.compliance ? JSON.stringify(turn.compliance) : null,
      toolCallsJson: turn.toolCalls ? JSON.stringify(turn.toolCalls) : null,
      outboundMessage: turn.outboundMessage ?? null,
    })
    .run();
}

export interface RecentTurn {
  inboundType: string;
  inboundText: string | null;
  outboundMessage: string | null;
  timestamp: string;
}

/** Recent turns in chronological order for the response history window. */
export function recentTurns(db: Db, conversationId: string, limit: number): RecentTurn[] {
  const rows = db
    .select()
    .from(conversationTurns)
    .where(eq(conversationTurns.conversationId, conversationId))
    .orderBy(desc(conversationTurns.turnIndex))
    .limit(limit)
    .all()
    .reverse();
  return rows.map((row) => ({
    inboundType: row.inboundType,
    inboundText:
      row.inboundType === "borrower_message"
        ? ((JSON.parse(row.inboundPayloadJson) as { text?: string }).text ?? null)
        : null,
    outboundMessage: row.outboundMessage,
    timestamp: row.timestamp,
  }));
}

// ---------------------------------------------------------------------------
// Execution traces (ported trace/persistence pattern)
// ---------------------------------------------------------------------------

export function startTrace(
  db: Db,
  trace: { traceId: string; conversationId: string; turnIndex: number; startedAt: string },
): void {
  db.insert(executionTraces)
    .values({
      traceId: trace.traceId,
      conversationId: trace.conversationId,
      turnIndex: trace.turnIndex,
      startedAt: trace.startedAt,
    })
    .run();
}

export function addTraceStep(
  db: Db,
  step: {
    traceId: string;
    stepIndex: number;
    name: string;
    input: Record<string, unknown>;
    output: Record<string, unknown>;
    timestamp?: string;
  },
): void {
  db.insert(traceSteps)
    .values({
      traceId: step.traceId,
      stepIndex: step.stepIndex,
      name: step.name,
      timestamp: step.timestamp ?? new Date().toISOString(),
      inputPayloadJson: JSON.stringify(step.input),
      outputPayloadJson: JSON.stringify(step.output),
    })
    .run();
}

export function completeTrace(db: Db, traceId: string, completedAt?: string): void {
  db.update(executionTraces)
    .set({ completedAt: completedAt ?? new Date().toISOString() })
    .where(eq(executionTraces.traceId, traceId))
    .run();
}
