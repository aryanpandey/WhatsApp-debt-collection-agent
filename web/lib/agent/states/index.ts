/**
 * State definitions registry.
 *
 * Each of the 5 states is a typed, data-driven config object with the 4
 * required components: `behaviour` (prose), `variance` (structured recursive
 * ladders + routing rules), `style` (messaging style), and `tools` (per-state
 * tool allowlist). Consumed by the prompt builder and the orchestrator.
 */
import type {
  AgentState,
  Disposition,
  EscalationReason,
  MachineState,
  ToolName,
} from "../types";
import { commitment } from "./commitment";
import { hardshipUnderstanding } from "./hardship-understanding";
import { intentDiscovery } from "./intent-discovery";
import { negotiation } from "./negotiation";
import { resolution } from "./resolution";

// ---------------------------------------------------------------------------
// Shared StateDefinition types
// ---------------------------------------------------------------------------

/** One rung of a recursive ladder. */
export interface LadderRung {
  rung: number;
  key: string;
  /** What this rung tries to achieve. */
  goal: string;
  /** Full behavioural detail for the rung. */
  detail: string;
  /** Loops allowed at this rung before descending. */
  maxLoops: number;
  /** What happens when the borrower declines / the rung exhausts. */
  onDecline: "descend" | "route" | "exit_ladder";
  /** Human-readable routing on success, e.g. "-> commitment". */
  onAccept: string;
}

/** A recursive ladder the orchestrator can track rung-by-rung. */
export interface Ladder {
  key: string;
  name: string;
  description: string;
  /** Ladders recurse: rungs loop up to maxLoops before descending. */
  recursive: boolean;
  rungs: LadderRung[];
}

/** A routing rule out of (or within) the state. */
export interface RoutingRule {
  when: string;
  target: MachineState;
  disposition?: Disposition;
  escalationReason?: EscalationReason;
  note?: string;
}

/**
 * Credit-score gate mechanics (negotiation): disclosure is required exactly
 * once per conversation before any settlement acceptance, tracked via
 * `conversation_state.credit_score_disclosed`.
 */
export interface CreditScoreGate {
  required: true;
  oncePerConversation: true;
  /** The moment the gate applies, e.g. "settlement_acceptance". */
  appliesBefore: string;
  /** Where the flag lives: conversation_state.credit_score_disclosed. */
  trackedBy: string;
  detail: string;
}

export interface StateVariance {
  ladders: Ladder[];
  routing: RoutingRule[];
  /** Named loop limits (rephrases, de-escalations, date counters, ...). */
  loopLimits: Record<string, number>;
  creditScoreGate?: CreditScoreGate;
  /** Escalation handoff templates per reason code (resolution). */
  handoffTemplates?: Partial<Record<EscalationReason, string>>;
}

export interface StyleProfileAdjustment {
  profile: string;
  adjustment: string;
}

export interface StyleConfig {
  tonality: string;
  maxSentences: number;
  languageRules: string;
  formatting?: string;
  profileAdjustments: StyleProfileAdjustment[];
}

export interface StateDefinition {
  name: AgentState;
  behaviour: string;
  variance: StateVariance;
  style: StyleConfig;
  /** Per-state tool allowlist — the orchestrator passes only these tools. */
  tools: ToolName[];
}

// ---------------------------------------------------------------------------
// Registry
// ---------------------------------------------------------------------------

export const STATE_DEFINITIONS: Record<AgentState, StateDefinition> = {
  intent_discovery: intentDiscovery,
  hardship_understanding: hardshipUnderstanding,
  negotiation,
  commitment,
  resolution,
};

export function getStateDefinition(name: AgentState): StateDefinition {
  return STATE_DEFINITIONS[name];
}
