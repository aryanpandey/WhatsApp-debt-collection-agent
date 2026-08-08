/**
 * Shared domain types for the 5-state agent.
 *
 * This module is dependency-free: state-machine, state definitions, tools,
 * and the DB layer all import from here to avoid cycles.
 */

// ---------------------------------------------------------------------------
// States
// ---------------------------------------------------------------------------

export const AGENT_STATES = [
  "intent_discovery",
  "hardship_understanding",
  "negotiation",
  "commitment",
  "resolution",
] as const;
export type AgentState = (typeof AGENT_STATES)[number];

/** States that make progress toward a payment outcome (dormant wake-up targets). */
export const PROGRESSION_STATES = [
  "intent_discovery",
  "hardship_understanding",
  "negotiation",
] as const;
export type ProgressionState = (typeof PROGRESSION_STATES)[number];

/**
 * Pseudo-state: a conversation starts unrouted until the LLM routing call
 * picks `intent_discovery` or `hardship_understanding` on the first turn.
 */
export const UNROUTED = "unrouted" as const;
export type MachineState = AgentState | typeof UNROUTED;

// ---------------------------------------------------------------------------
// Dispositions and escalation reasons
// ---------------------------------------------------------------------------

export const DISPOSITIONS = ["paid_closed", "escalated", "dormant"] as const;
export type Disposition = (typeof DISPOSITIONS)[number];

export const ESCALATION_REASONS = [
  "legal_threat",
  "do_not_contact",
  "abuse",
  "severe_hardship",
  "dispute",
  "zcm_timeout",
  "repeated_refusal",
] as const;
export type EscalationReason = (typeof ESCALATION_REASONS)[number];

// ---------------------------------------------------------------------------
// Borrower intents (7 intents carried over from the 11-state design)
// ---------------------------------------------------------------------------

export const BORROWER_INTENTS = [
  "unclear",
  "wants_settlement",
  "wants_closure",
  "refuses",
  "disputes",
  "hardship",
  "asks_time",
] as const;
export type BorrowerIntent = (typeof BORROWER_INTENTS)[number];

// ---------------------------------------------------------------------------
// Tools
// ---------------------------------------------------------------------------

export const TOOL_NAMES = [
  "get_customer_details",
  "get_acceptable_due_date",
  "get_borrower_profile",
  "calculate_settlement_options",
  "record_payment_commitment",
  "escalate_to_human",
  "schedule_follow_up",
] as const;
export type ToolName = (typeof TOOL_NAMES)[number];

// ---------------------------------------------------------------------------
// Conversation state records
// ---------------------------------------------------------------------------

/** Current position inside a state's recursive ladder. */
export interface LadderPosition {
  ladderKey: string;
  rung: number;
  loopsAtRung: number;
}

/**
 * Persisted snapshot of the 6-dim probabilistic micro-state belief: one
 * normalized distribution per dimension (atp / wtp / trust / cooperation /
 * urgency / phase), plus smoothing metadata. Mirrors the Python
 * `ProbabilisticMicroState.as_probability_dict()`; the math lives in
 * `micro-state.ts`.
 */
export interface MicroStateBeliefMeta {
  entropy: number;
  confidence: number;
  updatedAt: string;
  alpha: number;
  strongSignal: boolean;
}

export interface MicroStateBelief {
  atp: Record<string, number>;
  wtp: Record<string, number>;
  trust: Record<string, number>;
  cooperation: Record<string, number>;
  urgency: Record<string, number>;
  phase: Record<string, number>;
  meta: MicroStateBeliefMeta | null;
}

export interface ConversationStateRecord {
  conversationId: string;
  currentState: MachineState;
  ladder: LadderPosition | null;
  microState: MicroStateBelief | null;
  /** Exactly-once gate: settlement may only be accepted after disclosure. */
  creditScoreDisclosed: boolean;
  disposition: Disposition | null;
  escalationReason: EscalationReason | null;
  updatedAt: string;
}

// ---------------------------------------------------------------------------
// Tool-call records (persisted per turn, consumed by eval)
// ---------------------------------------------------------------------------

export interface ToolCallRecord {
  name: ToolName;
  arguments: Record<string, unknown>;
  result?: unknown;
  calledAt: string;
}

// ---------------------------------------------------------------------------
// Borrower profile + loan record (settlement details live here)
// ---------------------------------------------------------------------------

/** A permissible installment plan structure from the loan record. */
export interface InstallmentPlanStructure {
  installments: number;
  /** One amount per installment; the sum is the plan total. */
  installmentAmounts: number[];
  /** Days between consecutive installments. */
  intervalDays: number;
}

/**
 * Loan record stored on the borrower profile. Settlement details are sourced
 * from here — the borrower is never asked to propose a number.
 */
export interface LoanRecord {
  loanId: string;
  originalDueDate: string; // ISO date
  /** Settlement amount within [settlementFloor, TOS]. */
  settlementAmount: number;
  /** 2–3 permissible installment plan structures. */
  planStructures: InstallmentPlanStructure[];
}

export interface BorrowerProfileRecord {
  conversationId: string;
  borrowerId: string;
  fullName: string;
  preferredLanguage: string;
  zone: string;
  dpd: number;
  pos: number;
  tos: number;
  settlementFloor: number;
  registeredMobileLast4: string;
  metadata: Record<string, unknown>;
  loan: LoanRecord;
}
