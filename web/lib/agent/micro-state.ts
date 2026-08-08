/**
 * Probabilistic micro-state + classification engine.
 *
 * Belief math ported 1:1 from `src/state/micro_states.py`: six dimensions
 * (atp, wtp, trust, cooperation, urgency, phase) as normalized
 * distributions, temporal alpha-smoothing against the prior belief, and
 * label projection at confidence/margin thresholds.
 *
 * Inference ported from `src/nlp/micro_state_engine.py`, but the LLM JSON
 * call goes through the active ChatProvider (never Ollama directly). The
 * same call also yields the 7-intent classification + confidence, an
 * optional exit hint, and — on the first turn — the entry-routing decision
 * (intent_discovery vs hardship_understanding).
 */
import { BORROWER_INTENTS, type BorrowerIntent, type MicroStateBelief } from "./types";
import { EXIT_HINTS, type ExitHint } from "./state-machine";
import type { ChatProvider } from "./providers/types";

// ---------------------------------------------------------------------------
// Dimensions and labels (ported from micro_states.py)
// ---------------------------------------------------------------------------

export const ATP_LABELS = ["can_pay_full", "can_pay_partial", "cannot_pay", "unknown"] as const;
export const WTP_LABELS = ["willing", "hesitant", "refusing", "unknown"] as const;
export const TRUST_LABELS = ["high", "medium", "low"] as const;
export const COOPERATION_LABELS = ["cooperative", "evasive", "hostile"] as const;
export const URGENCY_LABELS = ["high", "medium", "low"] as const;
export const PHASE_LABELS = ["discovery", "alignment", "negotiation", "commitment"] as const;

export const MICRO_STATE_DIMENSIONS = [
  "atp",
  "wtp",
  "trust",
  "cooperation",
  "urgency",
  "phase",
] as const;
export type MicroStateDimension = (typeof MICRO_STATE_DIMENSIONS)[number];

const DIMENSION_LABELS: Record<MicroStateDimension, readonly string[]> = {
  atp: ATP_LABELS,
  wtp: WTP_LABELS,
  trust: TRUST_LABELS,
  cooperation: COOPERATION_LABELS,
  urgency: URGENCY_LABELS,
  phase: PHASE_LABELS,
};

// ---------------------------------------------------------------------------
// BeliefDistribution (ported from micro_states.py)
// ---------------------------------------------------------------------------

export interface ProjectedLabel {
  label: string;
  probability: number;
  margin: number;
  isConfident: boolean;
}

/** Normalized probability distribution over one micro-state dimension. */
export class BeliefDistribution {
  constructor(readonly probabilities: Record<string, number>) {}

  static uniform(labels: readonly string[]): BeliefDistribution {
    if (labels.length === 0) {
      throw new Error("BeliefDistribution requires at least one label.");
    }
    const probability = 1 / labels.length;
    return new BeliefDistribution(
      Object.fromEntries(labels.map((label) => [label, probability])),
    );
  }

  /** Create a normalized distribution from raw model/rule scores. */
  static fromScores(
    scores: Record<string, number>,
    labels: readonly string[],
  ): BeliefDistribution {
    if (labels.length === 0) {
      throw new Error("BeliefDistribution requires at least one label.");
    }
    const normalized = Object.fromEntries(
      labels.map((label) => [label, Math.max(Number(scores[label] ?? 0), 0)]),
    );
    const total = Object.values(normalized).reduce((sum, value) => sum + value, 0);
    if (total <= 0) return BeliefDistribution.uniform(labels);
    return new BeliefDistribution(
      Object.fromEntries(
        Object.entries(normalized).map(([label, value]) => [label, value / total]),
      ),
    );
  }

  probability(label: string): number {
    return this.probabilities[label] ?? 0;
  }

  /** Normalized entropy in [0, 1]; 1 means maximum uncertainty. */
  entropy(): number {
    const values = Object.values(this.probabilities);
    if (values.length <= 1) return 0;
    const raw = values.reduce(
      (sum, probability) => (probability > 0 ? sum - probability * Math.log(probability) : sum),
      0,
    );
    return raw / Math.log(values.length);
  }

  /**
   * Project to a hard label only when probability and margin are strong;
   * otherwise return `unknownLabel` with isConfident=false.
   */
  project(
    minProbability = 0.55,
    minMargin = 0.15,
    unknownLabel = "unknown",
  ): ProjectedLabel {
    const ranked = Object.entries(this.probabilities).sort((a, b) => b[1] - a[1]);
    const [topLabel, topProbability] = ranked[0];
    const secondProbability = ranked.length > 1 ? ranked[1][1] : 0;
    const margin = topProbability - secondProbability;
    const isConfident = topProbability >= minProbability && margin >= minMargin;
    return {
      label: isConfident ? topLabel : unknownLabel,
      probability: topProbability,
      margin,
      isConfident,
    };
  }

  /** Blend this prior with a likelihood distribution using alpha smoothing. */
  blendWith(likelihood: BeliefDistribution, alpha: number): BeliefDistribution {
    if (alpha < 0 || alpha > 1) throw new Error("alpha must be between 0 and 1.");
    const labels = Object.keys(this.probabilities);
    const scores = Object.fromEntries(
      labels.map((label) => [
        label,
        alpha * this.probability(label) + (1 - alpha) * likelihood.probability(label),
      ]),
    );
    return BeliefDistribution.fromScores(scores, labels);
  }
}

// ---------------------------------------------------------------------------
// ProbabilisticMicroState (ported from micro_states.py)
// ---------------------------------------------------------------------------

export interface MicroStateMeta {
  entropy: number;
  confidence: number;
  updatedAt: string;
  alpha: number;
  strongSignal: boolean;
}

export class ProbabilisticMicroState {
  constructor(
    readonly atp: BeliefDistribution,
    readonly wtp: BeliefDistribution,
    readonly trust: BeliefDistribution,
    readonly cooperation: BeliefDistribution,
    readonly urgency: BeliefDistribution,
    readonly phase: BeliefDistribution,
    readonly meta: MicroStateMeta | null = null,
  ) {}

  static uniform(updatedAt?: string): ProbabilisticMicroState {
    return new ProbabilisticMicroState(
      BeliefDistribution.uniform(ATP_LABELS),
      BeliefDistribution.uniform(WTP_LABELS),
      BeliefDistribution.uniform(TRUST_LABELS),
      BeliefDistribution.uniform(COOPERATION_LABELS),
      BeliefDistribution.uniform(URGENCY_LABELS),
      BeliefDistribution.uniform(PHASE_LABELS),
    ).withMeta(0, false, updatedAt);
  }

  /** Create a belief snapshot from LLM/rule likelihood scores. */
  static fromLikelihoods(
    likelihoods: Record<MicroStateDimension, Record<string, number>>,
    updatedAt?: string,
  ): ProbabilisticMicroState {
    return new ProbabilisticMicroState(
      BeliefDistribution.fromScores(likelihoods.atp, ATP_LABELS),
      BeliefDistribution.fromScores(likelihoods.wtp, WTP_LABELS),
      BeliefDistribution.fromScores(likelihoods.trust, TRUST_LABELS),
      BeliefDistribution.fromScores(likelihoods.cooperation, COOPERATION_LABELS),
      BeliefDistribution.fromScores(likelihoods.urgency, URGENCY_LABELS),
      BeliefDistribution.fromScores(likelihoods.phase, PHASE_LABELS),
    ).withMeta(0, false, updatedAt);
  }

  dimension(dimension: MicroStateDimension): BeliefDistribution {
    return this[dimension];
  }

  probability(dimension: MicroStateDimension, label: string): number {
    return this.dimension(dimension).probability(label);
  }

  projectedLabels(
    minProbability = 0.55,
    minMargin = 0.15,
  ): Record<MicroStateDimension, ProjectedLabel> {
    return Object.fromEntries(
      MICRO_STATE_DIMENSIONS.map((dimension) => [
        dimension,
        this.dimension(dimension).project(minProbability, minMargin),
      ]),
    ) as Record<MicroStateDimension, ProjectedLabel>;
  }

  meanEntropy(): number {
    const total = MICRO_STATE_DIMENSIONS.reduce(
      (sum, dimension) => sum + this.dimension(dimension).entropy(),
      0,
    );
    return total / MICRO_STATE_DIMENSIONS.length;
  }

  /** Attach derived entropy/confidence metadata to the belief state. */
  withMeta(alpha: number, strongSignal: boolean, updatedAt?: string): ProbabilisticMicroState {
    const entropy = this.meanEntropy();
    return new ProbabilisticMicroState(
      this.atp,
      this.wtp,
      this.trust,
      this.cooperation,
      this.urgency,
      this.phase,
      {
        entropy,
        confidence: 1 - entropy,
        updatedAt: updatedAt ?? new Date().toISOString(),
        alpha,
        strongSignal,
      },
    );
  }

  /** Serialize for persistence in conversation_state.micro_state_json. */
  toSnapshot(): MicroStateBelief {
    return {
      atp: { ...this.atp.probabilities },
      wtp: { ...this.wtp.probabilities },
      trust: { ...this.trust.probabilities },
      cooperation: { ...this.cooperation.probabilities },
      urgency: { ...this.urgency.probabilities },
      phase: { ...this.phase.probabilities },
      meta: this.meta ? { ...this.meta } : null,
    };
  }

  /** Rehydrate from a persisted snapshot. */
  static fromSnapshot(snapshot: MicroStateBelief): ProbabilisticMicroState {
    return new ProbabilisticMicroState(
      new BeliefDistribution(snapshot.atp),
      new BeliefDistribution(snapshot.wtp),
      new BeliefDistribution(snapshot.trust),
      new BeliefDistribution(snapshot.cooperation),
      new BeliefDistribution(snapshot.urgency),
      new BeliefDistribution(snapshot.phase),
      snapshot.meta ? { ...snapshot.meta } : null,
    );
  }
}

/** Applies turn-to-turn smoothing from prior belief and current likelihood. */
export class MicroStateBeliefUpdater {
  constructor(
    readonly alpha = 0.6,
    readonly strongSignalAlpha = 0.2,
  ) {
    if (alpha < 0 || alpha > 1 || strongSignalAlpha < 0 || strongSignalAlpha > 1) {
      throw new Error("alpha values must be between 0 and 1.");
    }
  }

  /** Return the posterior belief from prior and likelihood distributions. */
  update(
    prior: ProbabilisticMicroState | null,
    likelihood: ProbabilisticMicroState,
    strongSignal = false,
    updatedAt?: string,
  ): ProbabilisticMicroState {
    const effectiveAlpha = strongSignal ? this.strongSignalAlpha : this.alpha;
    if (!prior) {
      return likelihood.withMeta(0, strongSignal, updatedAt);
    }
    const posterior = new ProbabilisticMicroState(
      prior.atp.blendWith(likelihood.atp, effectiveAlpha),
      prior.wtp.blendWith(likelihood.wtp, effectiveAlpha),
      prior.trust.blendWith(likelihood.trust, effectiveAlpha),
      prior.cooperation.blendWith(likelihood.cooperation, effectiveAlpha),
      prior.urgency.blendWith(likelihood.urgency, effectiveAlpha),
      prior.phase.blendWith(likelihood.phase, effectiveAlpha),
    );
    return posterior.withMeta(effectiveAlpha, strongSignal, updatedAt);
  }
}

// ---------------------------------------------------------------------------
// Robust JSON-object parsing (ported from src/nlp/json_output.py)
// ---------------------------------------------------------------------------

/** Parse a JSON object from raw model text: strips markdown fences and
 *  surrounding prose, and rejects non-object JSON. */
export function parseJsonObject(text: string): Record<string, unknown> {
  let stripped = text.trim();
  if (stripped.startsWith("```")) {
    stripped = stripped.replace(/^```(?:json)?\s*/, "");
    stripped = stripped.replace(/\s*```$/, "");
  }
  let value: unknown;
  try {
    value = JSON.parse(stripped);
  } catch (error) {
    const match = /\{[\s\S]*\}/.exec(stripped);
    if (!match) throw error;
    value = JSON.parse(match[0]);
  }
  if (!value || typeof value !== "object" || Array.isArray(value)) {
    throw new Error("Expected a JSON object from model output.");
  }
  return value as Record<string, unknown>;
}

// ---------------------------------------------------------------------------
// Inference via the active ChatProvider
// ---------------------------------------------------------------------------

/** System prompt ported from src/integrations/ollama_client.py. */
export const AGENT_SYSTEM_PROMPT =
  "You are a polite, professional WhatsApp debt-resolution assistant for Riverline Financial Services in India. " +
  "Your primary goal is to collect the full outstanding amount (TOS — Total Outstanding Sum). " +
  "Always ask for full payment first. Only discuss settlement or partial payment " +
  "if the borrower explicitly asks for it or expresses inability to pay in full. " +
  "Never voluntarily mention or ask about: Do Not Call (DNC) lists, hardship circumstances, " +
  "legal cases, or abuse. Only acknowledge and handle these topics if the borrower raises them. " +
  "Keep responses concise and conversational. Do not present menus of options or multiple amounts to choose from.";

export interface TurnInference {
  microState: ProbabilisticMicroState;
  intent: BorrowerIntent;
  /** Intent classification confidence in [0, 1]. */
  intentConfidence: number;
  strongSignal: boolean;
  /** First turn only: the entry-routing decision, when the LLM returned one. */
  entry: "intent_discovery" | "hardship_understanding" | null;
  entryRationale: string | null;
  /** Borrower exit hint detected this turn, if any. */
  exitHint: ExitHint | null;
}

export interface InferTurnInput {
  text: string;
  /** Current machine state (or "unrouted" on the first turn). */
  specState: string;
  /** Safe scalar metadata (language, dpd, ...) for grounding. */
  metadata?: Record<string, string | number | boolean | null>;
  prior: ProbabilisticMicroState | null;
  firstTurn: boolean;
  updatedAt?: string;
}

function distributionFromPayload(
  payload: Record<string, unknown>,
  key: string,
): Record<string, number> {
  const value = payload[key];
  if (!value || typeof value !== "object" || Array.isArray(value)) return {};
  return Object.fromEntries(
    Object.entries(value as Record<string, unknown>).map(([label, score]) => [
      label,
      Number(score) || 0,
    ]),
  );
}

function buildInferenceMessages(input: InferTurnInput): string {
  const lines = [
    "Task: infer_micro_state_signal",
    "Return only JSON. Each dimension must be a probability distribution.",
    "Required keys: atp, wtp, trust, cooperation, urgency, phase, strong_signal, intent, intent_confidence, exit_hint.",
    "ATP labels: can_pay_full, can_pay_partial, cannot_pay, unknown.",
    "WTP labels: willing, hesitant, refusing, unknown.",
    "  - 'refusing' means the borrower refuses to engage or pay ANY amount at all.",
    "  - A borrower who cannot pay in full but is open to a settlement or partial payment is 'hesitant' or 'willing', NOT 'refusing'.",
    "Trust labels: high, medium, low.",
    "Cooperation labels: cooperative, evasive, hostile.",
    "  - 'hostile' means aggressive, threatening, or abusive behavior.",
    "  - A borrower who expresses hardship or asks for alternatives is 'cooperative', NOT 'hostile'.",
    "Urgency labels: high, medium, low.",
    "Phase labels: discovery, alignment, negotiation, commitment.",
    `Intent labels: ${BORROWER_INTENTS.join(", ")}.`,
    "intent_confidence: a number in [0, 1].",
    `exit_hint: one of ${EXIT_HINTS.join(", ")} when the borrower message hints an exit, else null.`,
  ];
  if (input.firstTurn) {
    lines.push(
      "This is the first borrower turn. Also return:",
      'entry: "intent_discovery" or "hardship_understanding" — hardship_understanding only when the message already carries hardship signals.',
      "entry_rationale: one short sentence.",
    );
  }
  lines.push(
    `Spec state: ${input.specState}`,
    `Metadata: ${JSON.stringify(input.metadata ?? {})}`,
    `Borrower message: ${input.text}`,
  );
  return lines.join("\n");
}

/**
 * Infers the probabilistic micro-state, the 7-intent classification, the
 * exit hint, and (first turn) the entry-routing decision — all from one
 * ChatProvider call.
 */
export class MicroStateEngine {
  constructor(
    private readonly provider: ChatProvider,
    private readonly updater = new MicroStateBeliefUpdater(),
  ) {}

  async inferTurn(input: InferTurnInput): Promise<TurnInference> {
    const response = await this.provider.chat({
      systemPrompt: AGENT_SYSTEM_PROMPT,
      messages: [{ role: "user", content: buildInferenceMessages(input) }],
    });
    const payload = parseJsonObject(response.text);

    const likelihood = ProbabilisticMicroState.fromLikelihoods(
      {
        atp: distributionFromPayload(payload, "atp"),
        wtp: distributionFromPayload(payload, "wtp"),
        trust: distributionFromPayload(payload, "trust"),
        cooperation: distributionFromPayload(payload, "cooperation"),
        urgency: distributionFromPayload(payload, "urgency"),
        phase: distributionFromPayload(payload, "phase"),
      },
      input.updatedAt,
    );
    const strongSignal = payload.strong_signal === true;
    const microState = this.updater.update(
      input.prior,
      likelihood,
      strongSignal,
      input.updatedAt,
    );

    const rawIntent = String(payload.intent ?? "unclear");
    const intent = (BORROWER_INTENTS as readonly string[]).includes(rawIntent)
      ? (rawIntent as BorrowerIntent)
      : "unclear";
    const rawConfidence = Number(payload.intent_confidence);
    const intentConfidence =
      Number.isFinite(rawConfidence) && rawConfidence >= 0 && rawConfidence <= 1
        ? rawConfidence
        : 0;

    let entry: TurnInference["entry"] = null;
    let entryRationale: string | null = null;
    if (input.firstTurn) {
      const rawEntry = String(payload.entry ?? "");
      if (rawEntry === "intent_discovery" || rawEntry === "hardship_understanding") {
        entry = rawEntry;
      }
      if (typeof payload.entry_rationale === "string") {
        entryRationale = payload.entry_rationale;
      }
    }

    const rawExitHint = payload.exit_hint;
    const exitHint =
      typeof rawExitHint === "string" &&
      (EXIT_HINTS as readonly string[]).includes(rawExitHint)
        ? (rawExitHint as ExitHint)
        : null;

    return {
      microState,
      intent,
      intentConfidence,
      strongSignal,
      entry,
      entryRationale,
      exitHint,
    };
  }
}
