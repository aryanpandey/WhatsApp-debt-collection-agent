/**
 * Conversation queries for the agent-mode HTTP layer (server-only).
 *
 * `lib/db/queries.ts` covers orchestrator persistence; these helpers shape
 * conversation lists/history for the API routes without touching the
 * orchestrator internals.
 */
import { randomUUID } from "node:crypto";
import { desc, eq } from "drizzle-orm";
import type {
  ConversationStateRecord,
  ToolCallRecord,
} from "../agent/types";
import type { Db } from "../db/client";
import {
  getBorrowerProfile,
  getConversationState,
  upsertBorrowerProfile,
} from "../db/queries";
import { conversations, conversationTurns } from "../db/schema";
import { DEMO_BORROWERS } from "../db/seed-data";

// ---------------------------------------------------------------------------
// Shapes returned by the API
// ---------------------------------------------------------------------------

export interface ConversationSummary {
  conversationId: string;
  borrowerId: string;
  fullName: string;
  status: string;
  currentState: string;
  disposition: string | null;
  turnCount: number;
  lastMessage: string | null;
  lastMessageRole: "agent" | "borrower" | "system" | null;
  lastActivity: string;
}

export interface DemoBorrowerOption {
  /** The seeded profile's conversation id — POST this to create a chat. */
  profileId: string;
  fullName: string;
  preferredLanguage: string;
  dpd: number;
  pos: number;
  metadata: Record<string, unknown>;
}

export interface ConversationTurnView {
  turnIndex: number;
  timestamp: string;
  inboundType: string;
  inboundText: string | null;
  eventType: string | null;
  stateBefore: string;
  stateAfter: string;
  outboundMessage: string | null;
  toolCalls: ToolCallRecord[];
  classification: Record<string, unknown> | null;
}

export interface ConversationDetail {
  conversationId: string;
  borrowerId: string;
  status: string;
  createdAt: string;
  fullName: string | null;
  state: ConversationStateRecord | null;
  turns: ConversationTurnView[];
}

// ---------------------------------------------------------------------------
// Queries
// ---------------------------------------------------------------------------

/** Demo borrowers offered by the "new conversation" picker. */
export function demoBorrowerOptions(): DemoBorrowerOption[] {
  return DEMO_BORROWERS.map((profile) => ({
    profileId: profile.conversationId,
    fullName: profile.fullName,
    preferredLanguage: profile.preferredLanguage,
    dpd: profile.dpd,
    pos: profile.pos,
    metadata: profile.metadata,
  }));
}

export function listConversations(db: Db): ConversationSummary[] {
  const rows = db.select().from(conversations).orderBy(desc(conversations.updatedAt)).all();
  return rows.map((row) => {
    const profile = getBorrowerProfile(db, row.conversationId);
    const state = getConversationState(db, row.conversationId);
    const turns = db
      .select()
      .from(conversationTurns)
      .where(eq(conversationTurns.conversationId, row.conversationId))
      .orderBy(desc(conversationTurns.turnIndex))
      .all();
    const last = turns[0];
    let lastMessage: string | null = null;
    let lastMessageRole: ConversationSummary["lastMessageRole"] = null;
    if (last) {
      if (last.outboundMessage) {
        lastMessage = last.outboundMessage;
        lastMessageRole = "agent";
      } else if (last.inboundType === "borrower_message") {
        lastMessage = (JSON.parse(last.inboundPayloadJson) as { text?: string }).text ?? null;
        lastMessageRole = "borrower";
      } else {
        lastMessage = `System event: ${(JSON.parse(last.inboundPayloadJson) as { event_type?: string }).event_type ?? last.inboundType}`;
        lastMessageRole = "system";
      }
    }
    return {
      conversationId: row.conversationId,
      borrowerId: row.borrowerId,
      fullName: profile?.fullName ?? row.borrowerId,
      status: row.status,
      currentState: state?.currentState ?? "unrouted",
      disposition: state?.disposition ?? null,
      turnCount: turns.length,
      lastMessage,
      lastMessageRole,
      lastActivity: last?.timestamp ?? row.updatedAt,
    };
  });
}

/**
 * Create a fresh conversation for one of the seeded demo borrowers. The
 * borrower profile is copied under the new conversation id so each chat has
 * independent state/turns.
 */
export function createConversationForBorrower(db: Db, profileId: string): ConversationSummary | null {
  const template = DEMO_BORROWERS.find((profile) => profile.conversationId === profileId);
  if (!template) return null;
  const conversationId = `${profileId}-${randomUUID().slice(0, 8)}`;
  const now = new Date().toISOString();
  db.insert(conversations)
    .values({
      conversationId,
      borrowerId: template.borrowerId,
      channel: "whatsapp",
      status: "active",
      createdAt: now,
      updatedAt: now,
    })
    .run();
  upsertBorrowerProfile(db, { ...template, conversationId });
  return {
    conversationId,
    borrowerId: template.borrowerId,
    fullName: template.fullName,
    status: "active",
    currentState: "unrouted",
    disposition: null,
    turnCount: 0,
    lastMessage: null,
    lastMessageRole: null,
    lastActivity: now,
  };
}

export function getConversationDetail(db: Db, conversationId: string): ConversationDetail | null {
  const row = db
    .select()
    .from(conversations)
    .where(eq(conversations.conversationId, conversationId))
    .get();
  if (!row) return null;
  const profile = getBorrowerProfile(db, conversationId);
  const state = getConversationState(db, conversationId);
  const turns = db
    .select()
    .from(conversationTurns)
    .where(eq(conversationTurns.conversationId, conversationId))
    .orderBy(conversationTurns.turnIndex)
    .all();
  return {
    conversationId: row.conversationId,
    borrowerId: row.borrowerId,
    status: row.status,
    createdAt: row.createdAt,
    fullName: profile?.fullName ?? null,
    state,
    turns: turns.map((turn) => {
      const payload = JSON.parse(turn.inboundPayloadJson) as Record<string, unknown>;
      return {
        turnIndex: turn.turnIndex,
        timestamp: turn.timestamp,
        inboundType: turn.inboundType,
        inboundText: turn.inboundType === "borrower_message" ? ((payload.text as string) ?? null) : null,
        eventType: turn.inboundType === "system_event" ? ((payload.event_type as string) ?? null) : null,
        stateBefore: turn.stateBefore,
        stateAfter: turn.stateAfter,
        outboundMessage: turn.outboundMessage,
        toolCalls: turn.toolCallsJson ? (JSON.parse(turn.toolCallsJson) as ToolCallRecord[]) : [],
        classification: turn.classificationJson
          ? (JSON.parse(turn.classificationJson) as Record<string, unknown>)
          : null,
      };
    }),
  };
}

/** Touch the conversation row after activity (turns/state live elsewhere). */
export function touchConversation(db: Db, conversationId: string): void {
  db.update(conversations)
    .set({ updatedAt: new Date().toISOString() })
    .where(eq(conversations.conversationId, conversationId))
    .run();
}
