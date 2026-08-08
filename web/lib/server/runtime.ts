/**
 * Shared server-side runtime helpers for the agent-mode API routes
 * (server-only — never import from client components).
 *
 * Provides a memoized local DB handle (migrations applied, demo borrowers
 * seeded once) and orchestrator factories. Lives outside `lib/agent/` and
 * `lib/db/` so the HTTP layer owns its own wiring.
 */
import { Orchestrator } from "../agent/orchestrator";
import { resolveProvider } from "../agent/providers/router";
import type { ChatProvider, ChatRequest, ChatResponse } from "../agent/providers/types";
import { createDb, type Db, type Sqlite } from "../db/client";
import { migrateDb } from "../db/migrate";
import { upsertBorrowerProfile } from "../db/queries";
import { DEMO_BORROWERS } from "../db/seed-data";

let cached: { db: Db; sqlite: Sqlite } | null = null;

/**
 * Local agent DB (better-sqlite3 file). Migrations run on first use and the
 * 4 demo borrower profiles are upserted (idempotent) so a fresh checkout is
 * immediately usable from the UI without running the CLI seed.
 */
export function getDb(): Db {
  if (!cached) {
    cached = createDb();
    migrateDb(cached.db);
    for (const profile of DEMO_BORROWERS) {
      upsertBorrowerProfile(cached.db, profile);
    }
  }
  return cached.db;
}

/**
 * Orchestrator wired to the active BYOK/local provider. Throws ProviderError
 * when no provider is configured — routes should map that to a 400.
 */
export function createOrchestrator(db: Db): Orchestrator {
  return new Orchestrator({ db, provider: resolveProvider(db) });
}

/**
 * Placeholder provider that refuses inference. System events never call the
 * provider, but the Orchestrator constructor requires one — this keeps the
 * events endpoint usable before any API key is configured.
 */
const NO_INFERENCE_PROVIDER: ChatProvider = {
  name: "anthropic",
  model: "none",
  chat(_request: ChatRequest): Promise<ChatResponse> {
    return Promise.reject(
      new Error("No LLM provider is configured; system events do not perform inference."),
    );
  },
};

/** Orchestrator for system events — never performs inference. */
export function createEventOrchestrator(db: Db): Orchestrator {
  return new Orchestrator({ db, provider: NO_INFERENCE_PROVIDER });
}

/** Mask a secret for display: everything hidden except the last 4 chars. */
export function maskSecret(secret: string): string {
  if (secret.length <= 4) return "••••";
  return `••••••••${secret.slice(-4)}`;
}
