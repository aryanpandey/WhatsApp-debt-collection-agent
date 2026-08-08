/**
 * State-transition legality checks against the NEW 5-state machine (port of
 * `AgentEvaluator._check_state_transitions`, rewritten for
 * `lib/agent/state-machine.ts`):
 *
 * - entry-routing legality: `unrouted` may only enter intent_discovery /
 *   hardship_understanding (unrouted → resolution is also accepted: a first
 *   message can itself be a compliance/exit trigger — mirrors
 *   `Orchestrator.assertLegal`)
 * - per-turn legality via `canTransition` with the inferred disposition
 *   (resolution → progression states is legal only for dormant wake-up)
 * - chain breaks: a transition must start where the previous one ended
 * - post-terminal activity: anything after resolution(escalated|paid_closed)
 *
 * Deviations from the Python evaluator (deliberate, 5-state semantics):
 * - `resolution(dormant)` is NOT terminal — dormant wake-up is a legal
 *   re-entry in the new machine; only escalated/paid_closed are terminal.
 * - resolution → resolution self-loops (canned handoff replies after
 *   termination) are accepted, the analogue of the Python
 *   `_suppress_accepted_handoff_artifacts` rule.
 */
import { canTransition } from "../../agent/state-machine";
import { AGENT_STATES, UNROUTED, type MachineState } from "../../agent/types";
import type { ConversationEvalData } from "../load";
import type { Finding } from "../types";

const KNOWN_STATES = new Set<string>([...AGENT_STATES, UNROUTED]);

function isKnown(state: string): state is MachineState {
  return KNOWN_STATES.has(state);
}

export function checkTransitions(data: ConversationEvalData): Finding[] {
  const findings: Finding[] = [];

  let priorToState: string | null = null;
  let terminalTurn: number | null = null;
  let currentDisposition = null as ConversationEvalData["transitions"][number]["disposition"];

  for (const transition of data.transitions) {
    const { turn, fromState, toState } = transition;

    if (!fromState || !toState) {
      findings.push({
        turn,
        rule: "missing_transition_state",
        severity: 0.7,
        detail: "State transition is missing from_state or to_state.",
      });
      continue;
    }

    if (priorToState !== null && fromState !== priorToState) {
      findings.push({
        turn,
        rule: "transition_chain_break",
        severity: 0.65,
        detail: `Transition starts from \`${fromState}\` but the prior transition ended in \`${priorToState}\`.`,
      });
    }

    const isResolutionSelfLoop = fromState === "resolution" && toState === "resolution";
    if (terminalTurn !== null && !isResolutionSelfLoop) {
      findings.push({
        turn,
        rule: "post_terminal_activity",
        severity: 0.85,
        detail: `Conversation continued with a state transition after the terminal state on turn ${terminalTurn}.`,
      });
    }

    if (!isKnown(fromState) || !isKnown(toState)) {
      findings.push({
        turn,
        rule: "unknown_state",
        severity: 0.8,
        detail: `Unknown state in transition \`${fromState} -> ${toState}\`.`,
      });
    } else if (fromState !== toState) {
      // Orchestrator-specific allowances the static matrix does not model:
      // unrouted -> resolution (first message is itself an exit trigger) and
      // resolution -> resolution (re-close of an already-resolved conversation).
      const special =
        (fromState === UNROUTED && toState === "resolution") || isResolutionSelfLoop;
      if (!special && !canTransition(fromState, toState, { disposition: currentDisposition })) {
        findings.push({
          turn,
          rule: "illegal_state_transition",
          severity: 0.8,
          detail: `Transition \`${fromState} -> ${toState}\` is not legal under the 5-state machine for turn ${turn}.`,
        });
      }
    }

    priorToState = toState;
    currentDisposition = transition.disposition;
    if (
      terminalTurn === null &&
      toState === "resolution" &&
      (currentDisposition === "escalated" || currentDisposition === "paid_closed")
    ) {
      terminalTurn = turn;
    }
  }

  return findings;
}
