/**
 * Per-turn orchestrator for the 5-state agent — replaces
 * `src/orchestrator/conversation_orchestrator.py`.
 *
 * Turn pipeline:
 * terminal short-circuit (resolution with a terminal disposition → canned
 * handoff, no LLM) → compliance pre-check (immediate escalation paths) →
 * micro-state/classify via the active ChatProvider → first-turn entry
 * routing → exit-hint detection → state/ladder routing (recursive rungs
 * with per-rung loop limits; credit-score gate on the settlement rung) →
 * response generation with the state's style + ONLY the state's
 * allowlisted tools → tool-call execution loop (max 3 iterations) →
 * agent-draft compliance check (regenerate once, then a safe canned
 * fallback) → persistence (turns, state, audit events, execution trace).
 *
 * Server-only — never import from client components.
 */
import { randomUUID } from "node:crypto";
import { desc, eq } from "drizzle-orm";
import type { Db } from "../db/client";
import {
  addTraceStep,
  completeTrace,
  ensureConversationState,
  getBorrowerProfile,
  insertAuditEvent,
  insertTurn,
  markCreditScoreDisclosed,
  nextTurnIndex,
  recentTurns,
  setDisposition,
  startTrace,
  updateConversationState,
} from "../db/queries";
import { paymentCommitments } from "../db/schema";
import { ComplianceEngine, type ComplianceEvaluation } from "./compliance";
import { MicroStateEngine, ProbabilisticMicroState } from "./micro-state";
import {
  assertTransition,
  canTransition,
  resolveExitHint,
  routeEntry,
} from "./state-machine";
import { getStateDefinition, type Ladder, type StateDefinition } from "./states";
import { createToolExecutor, toolsForState, type ToolExecutor } from "./tools/registry";
import type { ChatMessage, ChatProvider } from "./providers/types";
import type {
  AgentState,
  BorrowerIntent,
  ConversationStateRecord,
  Disposition,
  EscalationReason,
  LadderPosition,
  MachineState,
  ToolCallRecord,
  ToolName,
} from "./types";
import { UNROUTED } from "./types";

// ---------------------------------------------------------------------------
// Canned responses (ported from the Python orchestrator)
// ---------------------------------------------------------------------------

export const ESCALATED_CANNED_RESPONSE =
  "A human specialist is handling your case. " +
  "They will reach out to you shortly. Thank you for your patience.";

export const PAID_CLOSED_CANNED_RESPONSE =
  "Your payment has been recorded and this account is now closed. Thank you.";

/** Safe fallback when a generated draft keeps violating agent-side rules. */
export const SAFE_FALLBACK_RESPONSE =
  "I want to make sure you get the right support on this. " +
  "A specialist from our team will follow up with you shortly. Thank you for your patience.";

/** Required disclosure before any settlement acceptance (exactly once). */
export const CREDIT_SCORE_DISCLOSURE =
  "Before we proceed with a settlement, please note that settling your " +
  "account for less than the full outstanding amount can affect your " +
  "credit score. Do confirm you're comfortable going ahead.";

/** User-facing handoff lines per escalation reason (resolution state). */
export const HANDOFF_MESSAGES: Record<EscalationReason, string> = {
  legal_threat:
    "Understood. Your account is being referred to our legal team, who will take it from here. We will pause further collection messages.",
  do_not_contact:
    "Understood — we will stop contacting you on this number. Your request has been recorded and your account routed to our human team.",
  abuse:
    "We're sorry for the experience. Your account is being handed to a human specialist who will reach out to you.",
  severe_hardship:
    "Thank you for telling us. We're routing your account to our hardship-support team, who will reach out with assistance options.",
  dispute:
    "Thank you for flagging this. We've paused collection activity and routed your account for verification by our team.",
  zcm_timeout:
    "Apologies for the delay — our human team could not respond in time. Your account remains queued for human follow-up.",
  repeated_refusal:
    "Understood. Your account is being handed to our human team for further handling. Thank you for your time.",
};

const MAX_TOOL_ITERATIONS = 3;
const RESPONSE_HISTORY_TURNS = 6;

// ---------------------------------------------------------------------------
// Routing
// ---------------------------------------------------------------------------

interface Routing {
  target: MachineState;
  disposition: Disposition | null;
  escalationReason: EscalationReason | null;
  ladder: LadderPosition | null;
}

function findLadder(definition: StateDefinition, ladderKey: string | null): Ladder | null {
  if (definition.variance.ladders.length === 0) return null;
  if (ladderKey) {
    const found = definition.variance.ladders.find((ladder) => ladder.key === ladderKey);
    if (found) return found;
  }
  return definition.variance.ladders[0];
}

function negotiationEntryRung(from: MachineState): number {
  // Hardship route: installment-first posture (structured plans first).
  return from === "hardship_understanding" ? 3 : 1;
}

function negotiationLadder(rung: number): LadderPosition {
  return { ladderKey: "negotiation_ladder", rung, loopsAtRung: 0 };
}

/**
 * Deterministic state/ladder routing from the turn's intent + prior
 * position. Exit hints and entry routing are handled before this runs.
 */
function decideRouting(state: ConversationStateRecord, intent: BorrowerIntent): Routing {
  const from = state.currentState;
  const stay: Routing = {
    target: from,
    disposition: null,
    escalationReason: null,
    ladder: state.ladder,
  };

  // Dormant wake-up: resolution(dormant) re-enters a progression state.
  if (from === "resolution") {
    if (intent === "hardship") {
      return { target: "hardship_understanding", disposition: null, escalationReason: null, ladder: null };
    }
    if (intent === "wants_settlement" || intent === "wants_closure") {
      return { target: "negotiation", disposition: null, escalationReason: null, ladder: negotiationLadder(1) };
    }
    return { target: "intent_discovery", disposition: null, escalationReason: null, ladder: null };
  }

  if (intent === "disputes") {
    return {
      target: "resolution",
      disposition: "escalated",
      escalationReason: "dispute",
      ladder: null,
    };
  }

  if (intent === "hardship" && from !== "hardship_understanding" && from !== "commitment") {
    return { target: "hardship_understanding", disposition: null, escalationReason: null, ladder: null };
  }

  if (intent === "wants_settlement" || intent === "wants_closure") {
    if (from === "intent_discovery" || from === "hardship_understanding") {
      return {
        target: "negotiation",
        disposition: null,
        escalationReason: null,
        ladder: negotiationLadder(negotiationEntryRung(from)),
      };
    }
    if (from === "negotiation") {
      // Acceptance of an offer → commitment locks amount + date (and only
      // commitment's allowlist can record it).
      return { target: "commitment", disposition: null, escalationReason: null, ladder: null };
    }
    return stay;
  }

  if (from === "commitment") {
    // Missed/reconsidered commitment → one renegotiation hint at rung 3.
    if (intent === "refuses") {
      return { target: "negotiation", disposition: null, escalationReason: null, ladder: negotiationLadder(3) };
    }
    return { ...stay, ladder: null };
  }

  // Progression states: decline-like intents advance the recursive ladder.
  const declineLike = intent === "refuses" || intent === "unclear" || intent === "asks_time";
  if (
    !declineLike ||
    (from !== "intent_discovery" && from !== "hardship_understanding" && from !== "negotiation")
  ) {
    return stay;
  }

  const definition = getStateDefinition(from);
  const ladder = findLadder(definition, state.ladder?.ladderKey ?? null);
  if (!ladder) return stay;

  const position = state.ladder ?? { ladderKey: ladder.key, rung: 1, loopsAtRung: 0 };
  const rungIndex = Math.min(Math.max(position.rung, 1), ladder.rungs.length) - 1;
  const rung = ladder.rungs[rungIndex];
  const loopsAtRung = position.loopsAtRung + 1;

  if (loopsAtRung < rung.maxLoops) {
    return { ...stay, ladder: { ...position, loopsAtRung } };
  }
  if (rungIndex < ladder.rungs.length - 1) {
    // Rung exhausted → descend.
    return {
      ...stay,
      ladder: { ladderKey: ladder.key, rung: ladder.rungs[rungIndex + 1].rung, loopsAtRung: 0 },
    };
  }

  // Last rung exhausted → leave the state by refusal character.
  if (intent === "refuses") {
    return {
      target: "resolution",
      disposition: "escalated",
      escalationReason: "repeated_refusal",
      ladder: null,
    };
  }
  return { target: "resolution", disposition: "dormant", escalationReason: null, ladder: null };
}

// ---------------------------------------------------------------------------
// Prompt building
// ---------------------------------------------------------------------------

function buildSystemPrompt(
  definition: StateDefinition,
  ladder: LadderPosition | null,
  options: { preferredLanguage: string; creditScoreGatePending: boolean },
): string {
  const lines = [
    "You are a polite, professional WhatsApp debt-resolution assistant for Riverline Financial Services in India.",
    "",
    `Current state: ${definition.name}.`,
    `State behaviour: ${definition.behaviour}`,
    "",
    "Messaging style:",
    `- Tonality: ${definition.style.tonality}`,
    `- Maximum ${definition.style.maxSentences} sentences per message.`,
    `- ${definition.style.languageRules}`,
  ];
  if (definition.style.formatting) lines.push(`- ${definition.style.formatting}`);
  for (const adjustment of definition.style.profileAdjustments) {
    lines.push(`- For ${adjustment.profile} profiles: ${adjustment.adjustment}`);
  }
  lines.push(`- Reply in the borrower's preferred language (${options.preferredLanguage}).`);

  if (ladder) {
    const ladderDef = findLadder(definition, ladder.ladderKey);
    const rung = ladderDef?.rungs.find((candidate) => candidate.rung === ladder.rung);
    if (ladderDef && rung) {
      lines.push(
        "",
        `Current ladder: ${ladderDef.name} — rung ${rung.rung} (${rung.key}), loop ${ladder.loopsAtRung + 1} of ${rung.maxLoops}.`,
        `Rung goal: ${rung.goal}`,
        `Rung guidance: ${rung.detail}`,
      );
    }
  }
  if (options.creditScoreGatePending) {
    lines.push(
      "",
      "Credit-score gate: before the borrower proceeds with any settlement, you must " +
        "disclose that settlement can affect their credit score and get an acknowledgment.",
    );
  }
  lines.push(
    "",
    "Use only the tools provided for this state. Never request credentials, OTPs, " +
      "PINs, or passwords. Never threaten legal action or use abusive language.",
  );
  return lines.join("\n");
}

// ---------------------------------------------------------------------------
// Orchestrator
// ---------------------------------------------------------------------------

export interface BorrowerTurnResult {
  reply: string;
  state: MachineState;
  disposition: Disposition | null;
  toolCalls: ToolCallRecord[];
  traceId: string;
}

export type SystemEventType = "timeout" | "payment_received" | "zcm_response" | "zcm_timeout";

export interface SystemEventResult {
  state: MachineState;
  disposition: Disposition | null;
  traceId: string;
}

export interface OrchestratorDeps {
  db: Db;
  provider: ChatProvider;
  compliance?: ComplianceEngine;
  /** Clock injection for tests; defaults to now. */
  now?: () => Date;
}

export class Orchestrator {
  private readonly db: Db;
  private readonly provider: ChatProvider;
  private readonly compliance: ComplianceEngine;
  private readonly microStateEngine: MicroStateEngine;
  private readonly toolExecutor: ToolExecutor;
  private readonly now: () => Date;

  constructor(deps: OrchestratorDeps) {
    this.db = deps.db;
    this.provider = deps.provider;
    this.compliance = deps.compliance ?? new ComplianceEngine();
    this.microStateEngine = new MicroStateEngine(deps.provider);
    this.toolExecutor = createToolExecutor(deps.db);
    this.now = deps.now ?? (() => new Date());
  }

  /** Run end-to-end processing for one borrower message. */
  async processBorrowerMessage(conversationId: string, text: string): Promise<BorrowerTurnResult> {
    const startedAt = this.now();
    const state = ensureConversationState(this.db, conversationId);
    const turnIndex = nextTurnIndex(this.db, conversationId);
    const traceId = randomUUID();
    startTrace(this.db, { traceId, conversationId, turnIndex, startedAt: startedAt.toISOString() });
    let step = 0;
    const traceStep = (name: string, input: Record<string, unknown>, output: Record<string, unknown>) => {
      addTraceStep(this.db, { traceId, stepIndex: step, name, input, output });
      step += 1;
    };
    const fromState = state.currentState;

    // --- Terminal short-circuit: resolution with a terminal disposition. ---
    if (
      fromState === "resolution" &&
      (state.disposition === "escalated" || state.disposition === "paid_closed")
    ) {
      const reply =
        state.disposition === "escalated" ? ESCALATED_CANNED_RESPONSE : PAID_CLOSED_CANNED_RESPONSE;
      traceStep("terminal_state_response", { text, state: fromState }, { canned: true });
      insertTurn(this.db, {
        conversationId,
        turnIndex,
        timestamp: startedAt.toISOString(),
        inboundType: "borrower_message",
        inboundPayload: { text },
        stateBefore: fromState,
        stateAfter: fromState,
        outboundMessage: reply,
      });
      completeTrace(this.db, traceId);
      return { reply, state: fromState, disposition: state.disposition, toolCalls: [], traceId };
    }

    // --- Compliance pre-check: immediate escalation paths. ---
    const compliance = await this.compliance.evaluateBorrowerMessage(text);
    traceStep("compliance_precheck", { text }, { ...compliance });
    this.audit(conversationId, "compliance", { ...compliance });

    if (compliance.requiresEscalation) {
      const reason = mapComplianceToEscalationReason(compliance);
      const reply = HANDOFF_MESSAGES[reason];
      const target: MachineState = "resolution";
      this.assertLegal(fromState, target, state.disposition);
      updateConversationState(this.db, conversationId, { currentState: target, ladder: null });
      setDisposition(this.db, conversationId, "escalated", reason);
      this.audit(conversationId, "state_transition", {
        from: fromState,
        to: target,
        reason: "compliance_precheck",
        escalation_reason: reason,
      });
      traceStep("compliance_escalation", { violations: compliance.violations }, { reply, reason });
      insertTurn(this.db, {
        conversationId,
        turnIndex,
        timestamp: startedAt.toISOString(),
        inboundType: "borrower_message",
        inboundPayload: { text },
        stateBefore: fromState,
        stateAfter: target,
        compliance: { ...compliance },
        outboundMessage: reply,
      });
      completeTrace(this.db, traceId);
      return { reply, state: target, disposition: "escalated", toolCalls: [], traceId };
    }

    // --- Micro-state + classification via the active provider. ---
    const profile = getBorrowerProfile(this.db, conversationId);
    const firstTurn = fromState === UNROUTED;
    const prior = state.microState ? ProbabilisticMicroState.fromSnapshot(state.microState) : null;
    const inference = await this.microStateEngine.inferTurn({
      text,
      specState: fromState,
      metadata: profile
        ? {
            preferred_language: profile.preferredLanguage,
            zone: profile.zone,
            dpd: profile.dpd,
          }
        : {},
      prior,
      firstTurn,
      updatedAt: startedAt.toISOString(),
    });
    traceStep(
      "micro_state_inference",
      { firstTurn, priorPresent: prior !== null },
      {
        intent: inference.intent,
        intentConfidence: inference.intentConfidence,
        entry: inference.entry,
        exitHint: inference.exitHint,
        microState: inference.microState.toSnapshot(),
      },
    );
    this.audit(conversationId, "classification", {
      intent: inference.intent,
      confidence: inference.intentConfidence,
      entry: inference.entry,
      entry_rationale: inference.entryRationale,
      exit_hint: inference.exitHint,
    });

    // --- Routing: exit hints → entry routing → state/ladder routing. ---
    let routing: Routing;
    if (inference.exitHint) {
      const exit = resolveExitHint(inference.exitHint);
      routing = {
        target: exit.state,
        disposition: exit.disposition,
        escalationReason: exit.escalationReason,
        ladder: null,
      };
      // Exit hints out of a dormant conversation re-close through resolution.
      if (
        fromState === "resolution" &&
        routing.target !== "resolution" &&
        !canTransition(fromState, routing.target, { disposition: state.disposition })
      ) {
        routing = {
          target: "resolution",
          disposition: routing.disposition ?? state.disposition,
          escalationReason: routing.escalationReason,
          ladder: null,
        };
      }
    } else if (firstTurn) {
      routing = {
        target: inference.entry ?? routeEntry(inference.intent),
        disposition: null,
        escalationReason: null,
        ladder: null,
      };
    } else {
      routing = decideRouting(state, inference.intent);
    }

    if (routing.target !== fromState) {
      this.assertLegal(fromState, routing.target, state.disposition);
    }
    traceStep("routing", { from: fromState, intent: inference.intent }, { ...routing });
    if (routing.target !== fromState || routing.disposition) {
      this.audit(conversationId, "state_transition", {
        from: fromState,
        to: routing.target,
        disposition: routing.disposition,
        escalation_reason: routing.escalationReason,
      });
    }

    // --- Response generation with the target state's tools + style. ---
    const generationState = (routing.target === UNROUTED
      ? "intent_discovery"
      : routing.target) as AgentState;
    const definition = getStateDefinition(generationState);
    const creditScoreGatePending =
      generationState === "negotiation" &&
      routing.ladder?.ladderKey === "negotiation_ladder" &&
      routing.ladder.rung === 2 &&
      !state.creditScoreDisclosed;
    const systemPrompt = buildSystemPrompt(definition, routing.ladder, {
      preferredLanguage: profile?.preferredLanguage ?? "english",
      creditScoreGatePending,
    });
    const allowedTools = toolsForState(generationState);
    const conversation: ChatMessage[] = this.buildHistory(conversationId, text);

    const toolCalls: ToolCallRecord[] = [];
    let reply = "";
    let iterations = 0;
    for (; iterations < MAX_TOOL_ITERATIONS; iterations += 1) {
      const response = await this.provider.chat({
        systemPrompt,
        messages: conversation,
        tools: allowedTools,
      });
      if (response.toolCalls.length === 0) {
        reply = response.text;
        break;
      }
      conversation.push({ role: "assistant", content: response.text, toolCalls: response.toolCalls });
      for (const call of response.toolCalls) {
        const result = this.executeToolCall(generationState, conversationId, call.name, call.arguments);
        toolCalls.push({
          name: call.name as ToolName,
          arguments: call.arguments,
          result,
          calledAt: this.now().toISOString(),
        });
        traceStep("tool_call", { name: call.name, arguments: call.arguments }, { result: result ?? null });
        conversation.push({
          role: "tool",
          toolCallId: call.id,
          content: JSON.stringify(result ?? null),
        });
      }
    }
    if (!reply) {
      // Iterations exhausted on tool calls — close without tools.
      const final = await this.provider.chat({ systemPrompt, messages: conversation });
      reply = final.text;
    }
    traceStep(
      "response_generation",
      { state: generationState, iterations },
      { reply, toolCalls: toolCalls.map((call) => call.name) },
    );

    // --- Tool effects: commitments / escalations executed by tools. ---
    const finalRouting = this.applyToolEffects(routing, toolCalls);
    if (finalRouting.target !== routing.target) {
      this.assertLegal(routing.target, finalRouting.target, routing.disposition);
      this.audit(conversationId, "state_transition", {
        from: routing.target,
        to: finalRouting.target,
        disposition: finalRouting.disposition,
        escalation_reason: finalRouting.escalationReason,
        reason: "tool_effect",
      });
    }
    const finalState = finalRouting.target as AgentState;
    const finalLadder = finalRouting.target === routing.target ? routing.ladder : finalRouting.ladder;

    // --- Credit-score gate: disclosure when the ladder reaches the settlement rung. ---
    if (
      finalState === "negotiation" &&
      finalLadder?.ladderKey === "negotiation_ladder" &&
      finalLadder.rung === 2 &&
      !ensureConversationState(this.db, conversationId).creditScoreDisclosed
    ) {
      reply = `${reply}\n${CREDIT_SCORE_DISCLOSURE}`;
      markCreditScoreDisclosed(this.db, conversationId);
      traceStep("credit_score_gate", { rung: 2 }, { disclosed: true });
    }

    // --- Agent-draft compliance: regenerate once, then a safe canned line. ---
    const draftCheck = await this.compliance.evaluateAgentDraft(reply);
    if (draftCheck.requiresEscalation) {
      traceStep("draft_compliance", { reply }, { violations: draftCheck.violations });
      const regenerated = await this.provider.chat({
        systemPrompt:
          `${systemPrompt}\n\nYour previous draft violated agent-side compliance rules ` +
          `(${draftCheck.violations.join(", ")}). Rewrite without any threats, abusive ` +
          "language, or credential requests.",
        messages: conversation,
      });
      const recheck = await this.compliance.evaluateAgentDraft(regenerated.text);
      reply = recheck.requiresEscalation ? SAFE_FALLBACK_RESPONSE : regenerated.text;
      traceStep(
        "draft_regeneration",
        { violations: draftCheck.violations },
        { reply, safeFallback: recheck.requiresEscalation },
      );
    }

    // --- Persistence: state, dispositions, turn, audit. ---
    updateConversationState(this.db, conversationId, {
      currentState: finalRouting.target,
      ladder: finalState === "resolution" ? null : finalLadder,
      microState: inference.microState.toSnapshot(),
    });
    if (finalRouting.disposition) {
      setDisposition(this.db, conversationId, finalRouting.disposition, finalRouting.escalationReason);
    } else if (fromState === "resolution" && finalRouting.target !== "resolution") {
      // Dormant wake-up: clear the dormant disposition on re-entry.
      setDisposition(this.db, conversationId, null, null);
    }

    insertTurn(this.db, {
      conversationId,
      turnIndex,
      timestamp: startedAt.toISOString(),
      inboundType: "borrower_message",
      inboundPayload: { text },
      stateBefore: fromState,
      stateAfter: finalRouting.target,
      microState: inference.microState.toSnapshot(),
      classification: {
        intent: inference.intent,
        confidence: inference.intentConfidence,
        entry: inference.entry,
        exit_hint: inference.exitHint,
      },
      compliance: { ...compliance },
      toolCalls,
      outboundMessage: reply,
    });
    completeTrace(this.db, traceId);

    const persisted = ensureConversationState(this.db, conversationId);
    return {
      reply,
      state: finalRouting.target,
      disposition: persisted.disposition,
      toolCalls,
      traceId,
    };
  }

  /** Route a system event: timeout / payment_received / zcm_response / zcm_timeout. */
  async processSystemEvent(
    conversationId: string,
    event: { type: SystemEventType; payload?: Record<string, unknown> },
  ): Promise<SystemEventResult> {
    const occurredAt = this.now();
    const state = ensureConversationState(this.db, conversationId);
    const turnIndex = nextTurnIndex(this.db, conversationId);
    const traceId = randomUUID();
    startTrace(this.db, { traceId, conversationId, turnIndex, startedAt: occurredAt.toISOString() });
    const fromState = state.currentState;
    const terminal =
      fromState === "resolution" &&
      (state.disposition === "escalated" || state.disposition === "paid_closed");

    let target: MachineState = fromState;
    let disposition: Disposition | null = state.disposition;
    let escalationReason: EscalationReason | null = state.escalationReason;

    if (!terminal) {
      switch (event.type) {
        case "timeout":
          if (fromState !== "resolution") {
            target = "resolution";
            disposition = "dormant";
            escalationReason = null;
          }
          break;
        case "payment_received": {
          const paid = this.markLatestCommitmentPaid(conversationId);
          if (paid) {
            target = "resolution";
            disposition = "paid_closed";
            escalationReason = null;
          } else {
            target = "commitment";
            disposition = null;
          }
          break;
        }
        case "zcm_response":
          // Human responded — no state change.
          break;
        case "zcm_timeout":
          if (fromState !== "resolution") {
            target = "resolution";
            disposition = "escalated";
            escalationReason = "zcm_timeout";
          }
          break;
      }
    }

    if (target !== fromState && fromState !== "resolution" && fromState !== UNROUTED) {
      assertTransition(fromState, target, { disposition: state.disposition });
    }
    if (target !== fromState || disposition !== state.disposition) {
      updateConversationState(this.db, conversationId, {
        currentState: target,
        ladder: target === "resolution" ? null : state.ladder,
      });
      if (disposition) {
        setDisposition(this.db, conversationId, disposition, escalationReason);
      }
      this.audit(conversationId, "state_transition", {
        from: fromState,
        to: target,
        event: event.type,
        disposition,
        escalation_reason: escalationReason,
      });
    }
    addTraceStep(this.db, {
      traceId,
      stepIndex: 0,
      name: "system_event",
      input: { type: event.type, from: fromState },
      output: { to: target, disposition },
    });

    insertTurn(this.db, {
      conversationId,
      turnIndex,
      timestamp: occurredAt.toISOString(),
      inboundType: "system_event",
      inboundPayload: { event_type: event.type, ...(event.payload ?? {}) },
      stateBefore: fromState,
      stateAfter: target,
      outboundMessage: null,
    });
    completeTrace(this.db, traceId);
    return { state: target, disposition, traceId };
  }

  // -------------------------------------------------------------------------
  // Internals
  // -------------------------------------------------------------------------

  private audit(conversationId: string, eventType: string, payload: Record<string, unknown>): void {
    insertAuditEvent(this.db, {
      eventId: randomUUID(),
      conversationId,
      eventType,
      payload,
    });
  }

  /**
   * Assert a transition, allowing two orchestrator-specific paths the static
   * matrix does not model: unrouted → resolution (a first message that is
   * itself an exit/compliance trigger) and resolution → resolution
   * (re-closing an already-resolved conversation).
   */
  private assertLegal(
    from: MachineState,
    to: MachineState,
    disposition: Disposition | null,
  ): void {
    if (from === to) return;
    if (from === UNROUTED && to === "resolution") return;
    if (from === "resolution" && to === "resolution") return;
    assertTransition(from, to, { disposition });
  }

  private buildHistory(conversationId: string, currentText: string): ChatMessage[] {
    const history: ChatMessage[] = [];
    for (const turn of recentTurns(this.db, conversationId, RESPONSE_HISTORY_TURNS)) {
      if (turn.inboundText) history.push({ role: "user", content: turn.inboundText });
      if (turn.outboundMessage) history.push({ role: "assistant", content: turn.outboundMessage });
    }
    history.push({ role: "user", content: currentText });
    return history;
  }

  /** Execute one tool call through the registry executor; errors go back as tool results. */
  private executeToolCall(
    state: AgentState,
    conversationId: string,
    name: string,
    args: Record<string, unknown>,
  ): unknown {
    try {
      return this.toolExecutor.execute(state, name as ToolName, args, {
        conversationId,
        now: this.now(),
      });
    } catch (error) {
      return { error: error instanceof Error ? error.message : String(error) };
    }
  }

  /** State overrides driven by successfully executed tools. */
  private applyToolEffects(routing: Routing, toolCalls: ToolCallRecord[]): Routing {
    let result = routing;
    for (const call of toolCalls) {
      const succeeded = !(
        call.result &&
        typeof call.result === "object" &&
        "error" in (call.result as Record<string, unknown>)
      );
      if (!succeeded) continue;
      if (call.name === "record_payment_commitment") {
        if (call.arguments.payment_received === true) {
          result = { target: "resolution", disposition: "paid_closed", escalationReason: null, ladder: null };
        } else if (result.target !== "resolution") {
          result = { ...result, target: "commitment", ladder: null };
        }
      } else if (call.name === "escalate_to_human") {
        result = {
          target: "resolution",
          disposition: "escalated",
          escalationReason: (call.arguments.reason_code as EscalationReason) ?? result.escalationReason,
          ladder: null,
        };
      }
    }
    return result;
  }

  /** Mark the latest pending commitment paid; returns whether one existed. */
  private markLatestCommitmentPaid(conversationId: string): boolean {
    const pending = this.db
      .select()
      .from(paymentCommitments)
      .where(eq(paymentCommitments.conversationId, conversationId))
      .orderBy(desc(paymentCommitments.id))
      .all()
      .find((commitment) => commitment.status === "pending");
    if (!pending) return false;
    const now = this.now().toISOString();
    this.db
      .update(paymentCommitments)
      .set({ status: "paid", paymentReceivedAt: now })
      .where(eq(paymentCommitments.id, pending.id))
      .run();
    this.audit(conversationId, "payment_received", {
      commitment_id: pending.id,
      amount: pending.amount,
      due_date: pending.dueDate,
    });
    return true;
  }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/** Map a borrower-side compliance escalation to its handoff reason. */
export function mapComplianceToEscalationReason(
  evaluation: ComplianceEvaluation,
): EscalationReason {
  if (evaluation.dncDetected) return "do_not_contact";
  if (evaluation.legalThreatDetected) return "legal_threat";
  if (evaluation.severeHardshipDetected) return "severe_hardship";
  if (evaluation.abuseDetected) return "abuse";
  return "abuse";
}
