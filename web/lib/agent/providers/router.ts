/**
 * Provider router: resolves the active ChatProvider for a request.
 *
 * Key resolution order per provider: the local `api_keys` DB table (latest
 * row, AES-GCM decrypted) first, then env vars (ANTHROPIC_API_KEY /
 * OPENAI_API_KEY / MOONSHOT_API_KEY). Hard refusals:
 * - `ollama-local` is refused unless ENABLE_LOCAL_QWEN=true (local-only Qwen).
 * - every provider is refused in showcase mode (lib/mode.ts) — the deployed
 *   app never performs inference.
 */
import { desc, eq } from "drizzle-orm";
import type { Db } from "../../db/client";
import { apiKeys } from "../../db/schema";
import { isLocalQwenEnabled, isShowcaseMode } from "../../mode";
import { createAnthropicProvider } from "./anthropic";
import { decryptSecret } from "./crypto";
import { createMoonshotProvider } from "./moonshot";
import { createOllamaLocalProvider } from "./ollama-local";
import { createOpenAiProvider } from "./openai";
import { ProviderError, type ChatProvider, type ProviderName } from "./types";

const ENV_KEY_VARS: Partial<Record<ProviderName, string>> = {
  anthropic: "ANTHROPIC_API_KEY",
  openai: "OPENAI_API_KEY",
  moonshot: "MOONSHOT_API_KEY",
};

/** BYOK providers in default resolution order. */
const BYOK_PRIORITY: Exclude<ProviderName, "ollama-local">[] = [
  "anthropic",
  "openai",
  "moonshot",
];

/** Look up the stored (decrypted) key for a provider, or null. */
export function getStoredApiKey(db: Db, provider: ProviderName): string | null {
  const row = db
    .select()
    .from(apiKeys)
    .where(eq(apiKeys.provider, provider))
    .orderBy(desc(apiKeys.id))
    .get();
  if (!row) return null;
  return decryptSecret(row.encryptedKeyBlob);
}

function resolveApiKey(db: Db | null, provider: ProviderName): string | null {
  if (db) {
    const stored = getStoredApiKey(db, provider);
    if (stored) return stored;
  }
  const envVar = ENV_KEY_VARS[provider];
  if (envVar && process.env[envVar]) return process.env[envVar]!;
  return null;
}

function createByokProvider(provider: ProviderName, apiKey: string): ChatProvider {
  switch (provider) {
    case "anthropic":
      return createAnthropicProvider({ apiKey });
    case "openai":
      return createOpenAiProvider({ apiKey });
    case "moonshot":
      return createMoonshotProvider({ apiKey });
    default:
      throw new ProviderError(`Provider '${provider}' does not use API keys.`, provider);
  }
}

/**
 * Resolve the active provider for a request.
 *
 * `requested` pins a specific provider (e.g. a per-account selection);
 * otherwise the first BYOK provider with a key (DB then env) wins.
 */
export function resolveProvider(
  db: Db | null,
  requested?: ProviderName,
): ChatProvider {
  if (isShowcaseMode()) {
    throw new ProviderError(
      "LLM providers are disabled in showcase mode — the deployed app is read-only.",
    );
  }

  if (requested === "ollama-local") {
    if (!isLocalQwenEnabled()) {
      throw new ProviderError(
        "Provider 'ollama-local' is local-only and refused unless ENABLE_LOCAL_QWEN=true.",
        "ollama-local",
      );
    }
    return createOllamaLocalProvider();
  }

  const candidates = requested ? [requested] : BYOK_PRIORITY;
  for (const provider of candidates) {
    const apiKey = resolveApiKey(db, provider);
    if (apiKey) return createByokProvider(provider, apiKey);
  }

  if (requested) {
    const envVar = ENV_KEY_VARS[requested];
    throw new ProviderError(
      `No API key found for provider '${requested}' (checked the local api_keys ` +
        `table${envVar ? ` and the ${envVar} env var` : ""}).`,
      requested,
    );
  }
  throw new ProviderError(
    "No LLM provider configured — store a BYOK key in the local api_keys table " +
      "or set ANTHROPIC_API_KEY / OPENAI_API_KEY / MOONSHOT_API_KEY.",
  );
}
