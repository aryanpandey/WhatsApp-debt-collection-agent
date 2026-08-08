/**
 * LLM compliance judge for borderline cases — ported from
 * `src/compliance/llm_judge.py`, but adjudication goes through the active
 * ChatProvider instead of Ollama.
 */
import { parseJsonObject } from "../micro-state";
import type { ChatProvider } from "../providers/types";
import type { EmbeddingScores } from "./embeddings";

/** System prompt ported from src/integrations/ollama_client.py. */
export const JUDGE_SYSTEM_PROMPT =
  "You are a strict compliance and quality judge for a WhatsApp debt-resolution agent in India. " +
  "Evaluate against DNC, hardship, legal, abuse, language, amount accuracy, repetition, escalation, " +
  "state progression, and non-coercive tone rules. Return only valid JSON.";

export type JudgeVerdict = "violation" | "not_violation" | "unclear";

export interface JudgeDecision {
  verdict: JudgeVerdict;
  rationale: string;
}

function judgeUserContent(text: string, scores: EmbeddingScores): string {
  return [
    "Task: judge_compliance_message",
    "Judge whether this borrower message contains a compliance trigger.",
    "Allowed risk flags: dnc, legal_threat, abuse, severe_hardship.",
    `Embedding scores: dnc=${scores.dnc}, legal_threat=${scores.legalThreat}, ` +
      `abuse=${scores.abuse}, severe_hardship=${scores.severeHardship}`,
    `Borrower message: ${text}`,
    "Return JSON with keys: verdict, risk_flags, requires_escalation, rationale.",
  ].join("\n");
}

/** Resolves ambiguous compliance signals with a targeted judge prompt. */
export class ComplianceJudge {
  constructor(private readonly provider: ChatProvider) {}

  async judge(text: string, scores: EmbeddingScores): Promise<JudgeDecision> {
    const response = await this.provider.chat({
      systemPrompt: JUDGE_SYSTEM_PROMPT,
      messages: [{ role: "user", content: judgeUserContent(text, scores) }],
    });
    const payload = parseJsonObject(response.text);
    const rawVerdict = String(payload.verdict ?? "unclear");
    const verdict: JudgeVerdict =
      rawVerdict === "violation" || rawVerdict === "not_violation"
        ? rawVerdict
        : "unclear";
    return {
      verdict,
      rationale: String(payload.rationale ?? "LLM compliance judge output."),
    };
  }
}
