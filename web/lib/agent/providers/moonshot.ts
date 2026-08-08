/**
 * Kimi/Moonshot provider — OpenAI-compatible Chat Completions API.
 *
 * POST https://api.moonshot.ai/v1/chat/completions with Bearer auth. The
 * default model is `kimi-k2-0711-preview`; override via the `model` option
 * or the MOONSHOT_MODEL env var (the router wires the env var in).
 */
import {
  createOpenAiCompatibleProvider,
  type OpenAiCompatibleProviderOptions,
} from "./openai";
import type { ChatProvider } from "./types";

export const MOONSHOT_CHAT_COMPLETIONS_URL =
  "https://api.moonshot.ai/v1/chat/completions";
export const DEFAULT_MOONSHOT_MODEL = "kimi-k2-0711-preview";

export function createMoonshotProvider(
  options: OpenAiCompatibleProviderOptions,
): ChatProvider {
  return createOpenAiCompatibleProvider(
    "moonshot",
    MOONSHOT_CHAT_COMPLETIONS_URL,
    process.env.MOONSHOT_MODEL ?? DEFAULT_MOONSHOT_MODEL,
    options,
  );
}
