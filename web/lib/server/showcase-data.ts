/**
 * Reader for the committed showcase JSON (server-only — fs access).
 *
 * The curation pipeline (`scripts/export-showcase.ts`) writes curated
 * transcripts to `showcase-data/conversations/<id>.json` and aggregates to
 * `showcase-data/metrics.json`. The showcase/metrics pages render these
 * read-only in BOTH app modes — no DB, no inference, no secrets.
 *
 * Missing or malformed files are tolerated: readers return empty data so
 * the pages can render a friendly empty state.
 */
import fs from "node:fs";
import path from "node:path";

// ---------------------------------------------------------------------------
// Contract types (must match scripts/export-showcase.ts output exactly)
// ---------------------------------------------------------------------------

export type ViolationSeverity = "low" | "medium" | "high" | "critical";

export interface ShowcaseViolation {
  type: string;
  severity: ViolationSeverity;
  detail: string;
}

export interface ShowcaseToolCall {
  tool: string;
  args?: unknown;
  result?: unknown;
}

export interface ShowcaseTurn {
  speaker: "agent" | "borrower";
  text: string;
  state?: string;
  toolCalls?: ShowcaseToolCall[];
}

export interface ShowcaseConversation {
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
  violations: ShowcaseViolation[];
  turns: ShowcaseTurn[];
}

export interface ShowcaseMetrics {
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
// Filesystem access
// ---------------------------------------------------------------------------

const SHOWCASE_DIR = path.join(process.cwd(), "showcase-data");
const CONVERSATIONS_DIR = path.join(SHOWCASE_DIR, "conversations");
const METRICS_FILE = path.join(SHOWCASE_DIR, "metrics.json");

function readJsonFile(file: string): unknown | null {
  try {
    return JSON.parse(fs.readFileSync(file, "utf8"));
  } catch {
    return null;
  }
}

function isConversation(value: unknown): value is ShowcaseConversation {
  if (!value || typeof value !== "object") return false;
  const record = value as Record<string, unknown>;
  return (
    typeof record.id === "string" &&
    typeof record.title === "string" &&
    Array.isArray(record.turns)
  );
}

/** All curated conversations, sorted newest-first. Empty when none exist. */
export function listShowcaseConversations(): ShowcaseConversation[] {
  let files: string[] = [];
  try {
    files = fs
      .readdirSync(CONVERSATIONS_DIR)
      .filter((name) => name.endsWith(".json"));
  } catch {
    return [];
  }
  const conversations = files
    .map((name) => readJsonFile(path.join(CONVERSATIONS_DIR, name)))
    .filter(isConversation);
  return conversations.sort((a, b) => b.createdAt.localeCompare(a.createdAt));
}

/** One curated conversation by id, or null. */
export function getShowcaseConversation(id: string): ShowcaseConversation | null {
  // Guard against path traversal — ids come from the URL.
  if (!/^[a-zA-Z0-9_-]+$/.test(id)) return null;
  const value = readJsonFile(path.join(CONVERSATIONS_DIR, `${id}.json`));
  return isConversation(value) ? value : null;
}

/** Aggregate metrics, or null when the export has not run yet. */
export function getShowcaseMetrics(): ShowcaseMetrics | null {
  const value = readJsonFile(METRICS_FILE);
  if (!value || typeof value !== "object") return null;
  const record = value as Record<string, unknown>;
  if (typeof record.conversationCount !== "number") return null;
  return value as ShowcaseMetrics;
}
