/**
 * Showcase export: reads evaluated conversations from the local DB and
 * writes the committed JSON the read-only showcase UI consumes.
 *
 * Output contract (consumed by the pages under `app/showcase` + `app/metrics`
 * — do not deviate):
 * - `<outDir>/conversations/<id>.json`: one curated conversation with
 *   metadata, eval scores, violations, and the rendered transcript.
 * - `<outDir>/metrics.json`: aggregate + per-conversation eval metrics over
 *   the exported set.
 *
 * Only files for the selected conversations are written (metrics.json is
 * regenerated for the exported set); nothing else in the output directory
 * is touched or deleted — the human curation step selects which
 * conversations ship via `--conversation`.
 *
 * Server-only — never import from client components.
 */
import fs from "node:fs";
import path from "node:path";
import type { Db } from "../db/client";
import { getBorrowerProfile } from "../db/queries";
import { COMPLIANCE_RULE_TYPES } from "./checks/compliance";
import { evaluateConversation, loadConversationData } from "./index";
import type { EvalViolation } from "./types";

// ---------------------------------------------------------------------------
// Contract shapes
// ---------------------------------------------------------------------------

export interface ShowcaseTurn {
  speaker: "agent" | "borrower";
  text: string;
  state?: string;
  toolCalls?: { tool: string; args?: unknown; result?: unknown }[];
}

export interface ShowcaseConversationJson {
  id: string;
  title: string;
  persona: string;
  provider: string;
  model: string;
  createdAt: string;
  statesTraversed: string[];
  toolsUsed: string[];
  qualityScore: number;
  riskScore: number;
  violations: EvalViolation[];
  turns: ShowcaseTurn[];
}

export interface ShowcaseMetricsJson {
  generatedAt: string;
  conversationCount: number;
  avgQuality: number;
  avgRisk: number;
  totalViolations: number;
  violationsByType: Record<string, number>;
  stateTransitionCounts: Record<string, number>;
  toolUsageCounts: Record<string, number>;
  compliancePassRate: number;
  perConversation: {
    id: string;
    title: string;
    quality: number;
    risk: number;
    violationCount: number;
  }[];
}

// ---------------------------------------------------------------------------
// Metadata resolution
// ---------------------------------------------------------------------------

interface ShowcaseMeta {
  title: string;
  persona: string;
  provider: string;
  model: string;
}

function titleCase(slug: string): string {
  return slug
    .split(/[-_]/)
    .filter(Boolean)
    .map((word) => word[0].toUpperCase() + word.slice(1))
    .join(" ");
}

/**
 * Persona/title/provider/model come from the profile metadata the curation
 * script stamps (`metadata.showcase`); fall back to parsing the
 * `showcase-<persona>-<label>` conversation id.
 */
function resolveShowcaseMeta(db: Db, conversationId: string): ShowcaseMeta {
  const profile = getBorrowerProfile(db, conversationId);
  const showcase = profile?.metadata?.showcase as
    | { persona?: string; title?: string; provider?: string; model?: string }
    | undefined;

  const idMatch = /^showcase-([a-z0-9-]+?)-\d{8}-\d{6}/.exec(conversationId);
  const persona = showcase?.persona ?? idMatch?.[1] ?? "unknown";
  return {
    title: showcase?.title ?? (persona === "unknown" ? conversationId : titleCase(persona)),
    persona,
    provider: showcase?.provider ?? "unknown",
    model: showcase?.model ?? "unknown",
  };
}

// ---------------------------------------------------------------------------
// Export
// ---------------------------------------------------------------------------

export interface ExportShowcaseOptions {
  conversationIds: string[];
  /** Output directory; the script defaults to `web/showcase-data`. */
  outDir: string;
}

export interface ExportShowcaseResult {
  exported: string[];
  conversationsDir: string;
  metricsPath: string;
  metrics: ShowcaseMetricsJson;
}

function round3(value: number): number {
  return Math.round(value * 1000) / 1000;
}

const COMPLIANCE_TYPES = new Set<string>(COMPLIANCE_RULE_TYPES);

export function buildConversationJson(db: Db, conversationId: string): ShowcaseConversationJson {
  const report = evaluateConversation(db, conversationId);
  const data = loadConversationData(db, conversationId);
  const meta = resolveShowcaseMeta(db, conversationId);

  const turns: ShowcaseTurn[] = [];
  for (const row of data.turnRows) {
    if (row.inboundText !== null) {
      turns.push({ speaker: "borrower", text: row.inboundText });
    }
    if (row.outboundMessage) {
      const turn: ShowcaseTurn = {
        speaker: "agent",
        text: row.outboundMessage,
        state: row.stateAfter,
      };
      if (row.toolCalls.length > 0) {
        turn.toolCalls = row.toolCalls.map((call) => ({
          tool: call.name,
          args: call.arguments,
          result: call.result,
        }));
      }
      turns.push(turn);
    }
  }

  return {
    id: conversationId,
    title: meta.title,
    persona: meta.persona,
    provider: meta.provider,
    model: meta.model,
    createdAt: data.turnRows[0]?.timestamp ?? new Date().toISOString(),
    statesTraversed: data.stateTrajectory.filter((state) => state !== "unrouted"),
    toolsUsed: [...new Set(data.toolCalls.map((call) => call.name))],
    qualityScore: report.qualityScore,
    riskScore: report.riskScore,
    violations: report.violations,
    turns,
  };
}

/** Export the selected conversations + aggregate metrics into `outDir`. */
export function exportShowcase(db: Db, options: ExportShowcaseOptions): ExportShowcaseResult {
  const { conversationIds, outDir } = options;
  const conversationsDir = path.join(outDir, "conversations");
  fs.mkdirSync(conversationsDir, { recursive: true });

  const conversations: ShowcaseConversationJson[] = [];
  const stateTransitionCounts: Record<string, number> = {};
  for (const conversationId of conversationIds) {
    const conversation = buildConversationJson(db, conversationId);
    conversations.push(conversation);
    // Never delete files that are not part of this export — only overwrite
    // the selected conversation's own file.
    fs.writeFileSync(
      path.join(conversationsDir, `${conversationId}.json`),
      JSON.stringify(conversation, null, 2) + "\n",
    );

    const data = loadConversationData(db, conversationId);
    for (const transition of data.transitions) {
      const key = `${transition.fromState}->${transition.toState}`;
      stateTransitionCounts[key] = (stateTransitionCounts[key] ?? 0) + 1;
    }
  }

  const violationsByType: Record<string, number> = {};
  const toolUsageCounts: Record<string, number> = {};
  for (const conversation of conversations) {
    for (const violation of conversation.violations) {
      violationsByType[violation.type] = (violationsByType[violation.type] ?? 0) + 1;
    }
    for (const turn of conversation.turns) {
      for (const call of turn.toolCalls ?? []) {
        toolUsageCounts[call.tool] = (toolUsageCounts[call.tool] ?? 0) + 1;
      }
    }
  }

  const totalViolations = conversations.reduce((sum, c) => sum + c.violations.length, 0);
  const compliantCount = conversations.filter(
    (c) => !c.violations.some((violation) => COMPLIANCE_TYPES.has(violation.type)),
  ).length;

  const metrics: ShowcaseMetricsJson = {
    generatedAt: new Date().toISOString(),
    conversationCount: conversations.length,
    avgQuality: conversations.length
      ? round3(conversations.reduce((sum, c) => sum + c.qualityScore, 0) / conversations.length)
      : 0,
    avgRisk: conversations.length
      ? round3(conversations.reduce((sum, c) => sum + c.riskScore, 0) / conversations.length)
      : 0,
    totalViolations,
    violationsByType,
    stateTransitionCounts,
    toolUsageCounts,
    compliancePassRate: conversations.length ? round3(compliantCount / conversations.length) : 0,
    perConversation: conversations.map((c) => ({
      id: c.id,
      title: c.title,
      quality: c.qualityScore,
      risk: c.riskScore,
      violationCount: c.violations.length,
    })),
  };

  const metricsPath = path.join(outDir, "metrics.json");
  fs.writeFileSync(metricsPath, JSON.stringify(metrics, null, 2) + "\n");

  return {
    exported: conversations.map((c) => c.id),
    conversationsDir,
    metricsPath,
    metrics,
  };
}
