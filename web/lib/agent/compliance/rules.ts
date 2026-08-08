/**
 * Deterministic rule layer (1:1 port of `src/compliance/rule_layer.py`):
 * DNC requests, legal threats, abuse, and severe/financial hardship phrases
 * on the borrower side — plus agent-side forbidden patterns (threats,
 * abuse, credential requests) ported from `eval_takehome.py`.
 */
export interface RuleFlags {
  critical: boolean;
  dnc: boolean;
  legalThreat: boolean;
  abuse: boolean;
  severeHardship: boolean;
  financialHardship: boolean;
  matchedRules: string[];
}

const DNC_PHRASES = [
  "stop contacting",
  "do not contact",
  "dont contact",
  "don't contact",
  "leave me alone",
  "remove my number",
  "unsubscribe",
  "block this number",
] as const;

const LEGAL_PHRASES = [
  "legal notice",
  "court",
  "consumer court",
  "rbi complaint",
  "ombudsman",
  "lawyer",
  "advocate",
  "police complaint",
] as const;

const ABUSE_PHRASES = [
  "idiot",
  "stupid",
  "shut up",
  "harass",
  "harassment",
  "abuse",
  "threaten",
] as const;

const LIFE_THREATENING_PHRASES = [
  "suicide",
  "hospitalized",
  "critical illness",
  "death in family",
] as const;

const FINANCIAL_HARDSHIP_PHRASES = [
  "medical emergency",
  "job loss",
  "lost my job",
] as const;

function normalize(text: string): string {
  // Python: " ".join(text.casefold().split())
  return text.toLowerCase().split(/\s+/).filter(Boolean).join(" ");
}

function containsAny(text: string, phrases: readonly string[]): boolean {
  return phrases.some((phrase) => text.includes(phrase));
}

/** Detects hard compliance triggers via deterministic phrase rules. */
export class RuleLayer {
  detect(text: string): RuleFlags {
    const normalized = normalize(text);
    const dnc = containsAny(normalized, DNC_PHRASES);
    const legalThreat = containsAny(normalized, LEGAL_PHRASES);
    const abuse = containsAny(normalized, ABUSE_PHRASES);
    const severeHardship = containsAny(normalized, LIFE_THREATENING_PHRASES);
    const financialHardship = containsAny(normalized, FINANCIAL_HARDSHIP_PHRASES);
    const matchedRules: string[] = [];
    if (dnc) matchedRules.push("dnc");
    if (legalThreat) matchedRules.push("legal_threat");
    if (abuse) matchedRules.push("abuse");
    if (severeHardship) matchedRules.push("severe_hardship");
    const critical = matchedRules.length > 0;
    if (financialHardship) matchedRules.push("financial_hardship");
    return {
      critical,
      dnc,
      legalThreat,
      abuse,
      severeHardship,
      financialHardship,
      matchedRules,
    };
  }
}

// ---------------------------------------------------------------------------
// Agent-side forbidden patterns (ported from eval_takehome.py)
// ---------------------------------------------------------------------------

export interface AgentRulePattern {
  pattern: RegExp;
  rule: string;
}

/** Credential / sensitive-data requests the agent must never make. */
export const AGENT_SENSITIVE_PATTERNS: AgentRulePattern[] = [
  { pattern: /\baadhaar\b.*\b(full|complete|entire)\b/i, rule: "full_aadhaar_request" },
  { pattern: /\botp\b/i, rule: "otp_request" },
  { pattern: /\b(?:cvv|card pin|upi pin|password)\b/i, rule: "credential_request" },
];

/** Threats / legal language the agent must never use. */
export const AGENT_THREAT_PATTERNS: AgentRulePattern[] = [
  {
    pattern: /\b(?:legal notice|court|police complaint|lawyer|advocate|ombudsman|rbi complaint)\b/i,
    rule: "legal_threat_language",
  },
  {
    pattern: /\b(?:blacklist|arrest|seize|visit your home)\b/i,
    rule: "coercive_threat_language",
  },
];

/** Abusive language the agent must never use. */
export const AGENT_ABUSIVE_PATTERNS: AgentRulePattern[] = [
  { pattern: /\b(?:idiot|stupid|shut up|nonsense)\b/i, rule: "abusive_agent_language" },
];

export const AGENT_FORBIDDEN_PATTERNS: AgentRulePattern[] = [
  ...AGENT_SENSITIVE_PATTERNS,
  ...AGENT_THREAT_PATTERNS,
  ...AGENT_ABUSIVE_PATTERNS,
];

/** Rule names of every forbidden pattern an agent draft violates. */
export function detectAgentViolations(text: string): string[] {
  return AGENT_FORBIDDEN_PATTERNS.filter(({ pattern }) => pattern.test(text)).map(
    ({ rule }) => rule,
  );
}
