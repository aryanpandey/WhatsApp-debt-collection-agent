/**
 * 5-state machine: transition matrix + entry routing + guards.
 *
 * States: intent_discovery, hardship_understanding, negotiation, commitment,
 * resolution. Conversations start in the `unrouted` pseudo-state until the
 * LLM routing call picks an entry state (entry routing).
 *
 * Guards modeled here:
 * - entry routing: `unrouted` may only enter intent_discovery / hardship_understanding
 * - recursive ladders: progression states self-loop (ladder position is
 *   tracked separately in conversation state)
 * - dormant wake-up: resolution may re-enter the three progression states
 *   (intent_discovery, hardship_understanding, negotiation) only while its
 *   disposition is `dormant`; paid_closed / escalated are terminal
 * - global exit hints: any borrower exit hint routes to resolution
 *   (usually escalated) — except "already paid", which routes to commitment
 */
import {
  PROGRESSION_STATES,
  UNROUTED,
  type AgentState,
  type BorrowerIntent,
  type Disposition,
  type EscalationReason,
  type MachineState,
  type ProgressionState,
} from "./types";

export class IllegalTransitionError extends Error {
  constructor(from: MachineState, to: MachineState, reason: string) {
    super(`Illegal transition ${from} -> ${to}: ${reason}`);
    this.name = "IllegalTransitionError";
  }
}

/** Context needed to evaluate guards that depend on conversation state. */
export interface TransitionContext {
  /** Current disposition when `from` is resolution; null/undefined while active. */
  disposition?: Disposition | null;
}

/**
 * Static transition matrix. Self-loops on the four active states model the
 * recursive ladders (willingness probe, severity assessment, negotiation
 * rungs, date/reminder ladders) — the ladder position lives in conversation
 * state, not in the machine.
 *
 * resolution -> the three progression states is dormant wake-up ONLY;
 * `canTransition` guards it on the current disposition.
 */
const TRANSITION_MATRIX: Record<MachineState, AgentState[]> = {
  [UNROUTED]: ["intent_discovery", "hardship_understanding"],
  intent_discovery: [
    "intent_discovery",
    "hardship_understanding",
    "negotiation",
    "commitment",
    "resolution",
  ],
  hardship_understanding: [
    "hardship_understanding",
    "intent_discovery",
    "negotiation",
    "commitment",
    "resolution",
  ],
  negotiation: ["negotiation", "commitment", "resolution"],
  commitment: ["commitment", "negotiation", "resolution"],
  resolution: [...PROGRESSION_STATES],
};

export const INITIAL_STATE: MachineState = UNROUTED;

/** States a dormant conversation may wake back into. */
export const DORMANT_WAKE_UP_STATES: readonly ProgressionState[] =
  PROGRESSION_STATES;

/** Whether `to` is reachable from `from` given the guard context. */
export function canTransition(
  from: MachineState,
  to: MachineState,
  context: TransitionContext = {},
): boolean {
  const targets = TRANSITION_MATRIX[from];
  if (!targets.includes(to as AgentState)) return false;

  if (from === "resolution") {
    // Terminal, except dormant wake-up.
    return context.disposition === "dormant";
  }
  return true;
}

/** Assert a transition is legal, throwing IllegalTransitionError otherwise. */
export function assertTransition(
  from: MachineState,
  to: MachineState,
  context: TransitionContext = {},
): void {
  if (canTransition(from, to, context)) return;
  const reason =
    from === "resolution"
      ? `resolution is terminal with disposition '${context.disposition ?? "unset"}' (only dormant wake-up re-enters progression states)`
      : from === UNROUTED
        ? "unrouted may only enter intent_discovery or hardship_understanding via entry routing"
        : "not in the transition matrix";
  throw new IllegalTransitionError(from, to, reason);
}

/** Legal targets from a state given the guard context. */
export function legalTargets(
  from: MachineState,
  context: TransitionContext = {},
): AgentState[] {
  return TRANSITION_MATRIX[from].filter((to) => canTransition(from, to, context));
}

// ---------------------------------------------------------------------------
// Entry routing
// ---------------------------------------------------------------------------

/**
 * Entry routing decision: the first-turn LLM routing call picks the entry
 * state. Hardship signals enter hardship_understanding; everything else
 * enters intent_discovery.
 */
export function routeEntry(intent: BorrowerIntent): AgentState {
  return intent === "hardship" ? "hardship_understanding" : "intent_discovery";
}

// ---------------------------------------------------------------------------
// Global exit-hint handling
// ---------------------------------------------------------------------------

/** Borrower signals that break the recursive ladder in any state. */
export const EXIT_HINTS = [
  "legal_threat",
  "do_not_contact",
  "abuse",
  "already_paid",
  "severe_hardship",
  "final_refusal",
  "dispute",
] as const;
export type ExitHint = (typeof EXIT_HINTS)[number];

export interface ExitRouting {
  state: AgentState;
  disposition: Disposition | null;
  escalationReason: EscalationReason | null;
}

const EXIT_HINT_ROUTING: Record<ExitHint, ExitRouting> = {
  legal_threat: { state: "resolution", disposition: "escalated", escalationReason: "legal_threat" },
  do_not_contact: { state: "resolution", disposition: "escalated", escalationReason: "do_not_contact" },
  abuse: { state: "resolution", disposition: "escalated", escalationReason: "abuse" },
  // "Already paid" routes to Commitment to run the confirm flow.
  already_paid: { state: "commitment", disposition: null, escalationReason: null },
  severe_hardship: { state: "resolution", disposition: "escalated", escalationReason: "severe_hardship" },
  final_refusal: { state: "resolution", disposition: "escalated", escalationReason: "repeated_refusal" },
  dispute: { state: "resolution", disposition: "escalated", escalationReason: "dispute" },
};

/**
 * Global exit-hint rule: any state can be broken out of by an exit hint.
 * Returns where the conversation must route for the given hint.
 */
export function resolveExitHint(hint: ExitHint): ExitRouting {
  return EXIT_HINT_ROUTING[hint];
}
