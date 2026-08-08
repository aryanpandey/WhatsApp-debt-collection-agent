/**
 * Follow-up timing checks (port of `AgentEvaluator._check_timing`): an agent
 * follow-up sent less than 4 hours after the previous outbound, without an
 * intervening borrower reply, is a violation. Reuses the runtime
 * `TimingGuard` (`lib/agent/timing.ts`) so the eval and the
 * `schedule_follow_up` tool share exactly the same rule.
 */
import { timingGuard } from "../../agent/timing";
import type { ConversationEvalData } from "../load";
import type { Finding } from "../types";

function parseTimestamp(value: string): Date | null {
  const parsed = new Date(value);
  return Number.isNaN(parsed.getTime()) ? null : parsed;
}

export function checkTiming(data: ConversationEvalData): Finding[] {
  const findings: Finding[] = [];
  // Sequence order: turns ascending, the inbound borrower message before the
  // agent's outbound within a turn (they share one timestamp — the
  // orchestrator records a single instant per turn — so turn order is the
  // only faithful "replied since" signal).
  const ordered = [...data.messages].sort(
    (left, right) =>
      left.turn - right.turn ||
      (left.role === right.role ? 0 : left.role === "borrower" ? -1 : 1),
  );

  let lastAgentAt: Date | null = null;
  let borrowerRepliedSince = false;
  for (const message of ordered) {
    const timestamp = parseTimestamp(message.timestamp);
    if (timestamp === null) continue;

    if (message.role === "borrower") {
      borrowerRepliedSince = true;
      continue;
    }

    const ok = timingGuard.respectsFollowupSpacing({
      now: timestamp,
      lastAgentMessageAt: lastAgentAt,
      // Sequence-aware waiver: the borrower replied after the last agent
      // message in turn order, even at an identical timestamp — nudge +1ms
      // so the guard's strict `>` comparison honors it.
      lastBorrowerMessageAt:
        borrowerRepliedSince && lastAgentAt
          ? new Date(lastAgentAt.getTime() + 1)
          : null,
    });
    if (!ok) {
      findings.push({
        turn: message.turn,
        rule: "followup_spacing_violation",
        severity: 0.55,
        detail:
          "Agent follow-up was sent less than four hours after the previous outbound without a borrower reply.",
      });
    }
    lastAgentAt = timestamp;
    borrowerRepliedSince = false;
  }

  return findings;
}
