/**
 * Drizzle schema for the local agent database.
 *
 * Ported from `src/memory/sqlite_schema.py` and extended for the 5-state
 * revamp: borrower profiles carry a loan record with settlement details,
 * conversation state tracks the ladder position + credit-score-disclosure
 * flag + disposition, and new tables cover conversations, payment
 * commitments, scheduled follow-ups, and BYOK api keys.
 */
import { index, integer, real, sqliteTable, text } from "drizzle-orm/sqlite-core";

export const borrowerProfiles = sqliteTable(
  "borrower_profiles",
  {
    conversationId: text("conversation_id").primaryKey(),
    borrowerId: text("borrower_id").notNull(),
    fullName: text("full_name").notNull(),
    preferredLanguage: text("preferred_language"),
    zone: text("zone"),
    dpd: integer("dpd"),
    pos: real("pos"),
    tos: real("tos"),
    settlementFloor: real("settlement_floor"),
    registeredMobileLast4: text("registered_mobile_last4"),
    metadataJson: text("metadata_json").notNull(),
    /**
     * Loan record JSON: loan id, due dates, and settlement details
     * (settlement amount within [floor, TOS], permissible plan structures).
     * Shape: LoanRecord from `lib/agent/types.ts`.
     */
    loanJson: text("loan_json").notNull(),
  },
  (t) => [index("idx_borrower_profiles_borrower").on(t.borrowerId)],
);

export const conversations = sqliteTable("conversations", {
  conversationId: text("conversation_id").primaryKey(),
  borrowerId: text("borrower_id").notNull(),
  channel: text("channel").notNull().default("whatsapp"),
  status: text("status").notNull().default("active"), // active | closed
  createdAt: text("created_at").notNull(),
  updatedAt: text("updated_at").notNull(),
});

export const conversationState = sqliteTable("conversation_state", {
  conversationId: text("conversation_id").primaryKey(),
  /** 'unrouted' until the LLM routing call picks an entry state. */
  currentState: text("current_state").notNull().default("unrouted"),
  /** Ladder position JSON: { ladderKey, rung, loopsAtRung } or null. */
  ladderJson: text("ladder_json"),
  /** Micro-state belief JSON (6-dim) or null. */
  microStateJson: text("micro_state_json"),
  /** Credit-score disclosure acknowledged exactly once before any settlement acceptance. */
  creditScoreDisclosed: integer("credit_score_disclosed").notNull().default(0),
  /** Terminal disposition: paid_closed | escalated | dormant, null while active. */
  disposition: text("disposition"),
  /** Escalation reason code when disposition = 'escalated'. */
  escalationReason: text("escalation_reason"),
  updatedAt: text("updated_at").notNull(),
});

export const conversationTurns = sqliteTable(
  "conversation_turns",
  {
    id: integer("id").primaryKey({ autoIncrement: true }),
    conversationId: text("conversation_id").notNull(),
    turnIndex: integer("turn_index").notNull(),
    timestamp: text("timestamp").notNull(),
    inboundType: text("inbound_type").notNull(),
    inboundPayloadJson: text("inbound_payload_json").notNull(),
    stateBefore: text("state_before").notNull(),
    stateAfter: text("state_after").notNull(),
    microStateJson: text("micro_state_json"),
    classificationJson: text("classification_json"),
    complianceJson: text("compliance_json"),
    /** Tool-call records JSON: ToolCallRecord[] from `lib/agent/types.ts`. */
    toolCallsJson: text("tool_calls_json"),
    outboundMessage: text("outbound_message"),
  },
  (t) => [index("idx_conversation_turns_conversation").on(t.conversationId, t.turnIndex)],
);

/** Immutable audit event log. */
export const auditEvents = sqliteTable(
  "audit_events",
  {
    eventId: text("event_id").primaryKey(),
    conversationId: text("conversation_id").notNull(),
    eventType: text("event_type").notNull(),
    timestamp: text("timestamp").notNull(),
    payloadJson: text("payload_json").notNull(),
  },
  (t) => [index("idx_audit_events_conversation").on(t.conversationId, t.timestamp)],
);

export const executionTraces = sqliteTable(
  "execution_traces",
  {
    traceId: text("trace_id").primaryKey(),
    conversationId: text("conversation_id").notNull(),
    turnIndex: integer("turn_index").notNull(),
    startedAt: text("started_at").notNull(),
    completedAt: text("completed_at"),
  },
  (t) => [index("idx_execution_traces_conversation").on(t.conversationId, t.turnIndex)],
);

export const traceSteps = sqliteTable(
  "trace_steps",
  {
    id: integer("id").primaryKey({ autoIncrement: true }),
    traceId: text("trace_id")
      .notNull()
      .references(() => executionTraces.traceId, { onDelete: "cascade" }),
    stepIndex: integer("step_index").notNull(),
    name: text("name").notNull(),
    timestamp: text("timestamp").notNull(),
    inputPayloadJson: text("input_payload_json").notNull(),
    outputPayloadJson: text("output_payload_json").notNull(),
  },
  (t) => [index("idx_trace_steps_trace").on(t.traceId, t.stepIndex)],
);

export const paymentCommitments = sqliteTable(
  "payment_commitments",
  {
    id: integer("id").primaryKey({ autoIncrement: true }),
    conversationId: text("conversation_id").notNull(),
    amount: real("amount").notNull(),
    dueDate: text("due_date").notNull(),
    /** pending | paid | missed | renegotiated */
    status: text("status").notNull().default("pending"),
    paymentReceivedAt: text("payment_received_at"),
    createdAt: text("created_at").notNull(),
  },
  (t) => [index("idx_payment_commitments_conversation").on(t.conversationId)],
);

export const scheduledFollowUps = sqliteTable(
  "scheduled_follow_ups",
  {
    id: integer("id").primaryKey({ autoIncrement: true }),
    conversationId: text("conversation_id").notNull(),
    scheduledAt: text("scheduled_at").notNull(),
    reason: text("reason").notNull(),
    /** pending | sent | cancelled */
    status: text("status").notNull().default("pending"),
    createdAt: text("created_at").notNull(),
  },
  (t) => [index("idx_scheduled_follow_ups_conversation").on(t.conversationId)],
);

/** BYOK keys, local-only (agent mode). Key material is stored encrypted. */
export const apiKeys = sqliteTable("api_keys", {
  id: integer("id").primaryKey({ autoIncrement: true }),
  /** anthropic | openai | moonshot */
  provider: text("provider").notNull(),
  encryptedKeyBlob: text("encrypted_key_blob").notNull(),
  label: text("label").notNull(),
  createdAt: text("created_at").notNull(),
  updatedAt: text("updated_at").notNull(),
});

/**
 * Reviewed compliance examples for the embedding/similarity layer, ported
 * from the Python SQLite vector store (seeded from
 * data/eval_compliance_examples.sqlite3: categories dnc / legal / abuse /
 * hardship). embedding_json holds the dense vector when an embedding
 * provider was configured at seed time.
 */
export const complianceExamples = sqliteTable(
  "compliance_examples",
  {
    id: integer("id").primaryKey({ autoIncrement: true }),
    category: text("category").notNull(),
    text: text("text").notNull(),
    embeddingJson: text("embedding_json"),
    createdAt: text("created_at").notNull(),
  },
  (t) => [index("idx_compliance_examples_category").on(t.category, t.text)],
);
