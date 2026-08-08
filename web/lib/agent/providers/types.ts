/**
 * ChatProvider contract shared by all LLM providers.
 *
 * One interface behind which Anthropic, OpenAI, Kimi/Moonshot, and the
 * local-only Ollama Qwen sit: a system prompt + message list + the tool
 * registry's JSON-schema definitions go in; assistant text and optional
 * tool calls come out. Every LLM call in the agent goes through this
 * interface so tests can fake it.
 *
 * Server-only — never import from client components.
 */
import type { ToolDefinition } from "../tools/registry";

export const PROVIDER_NAMES = [
  "anthropic",
  "openai",
  "moonshot",
  "ollama-local",
] as const;
export type ProviderName = (typeof PROVIDER_NAMES)[number];

/** A normalized tool call parsed from a provider response. */
export interface ProviderToolCall {
  id: string;
  name: string;
  arguments: Record<string, unknown>;
}

/**
 * Normalized chat message. `tool` messages carry a tool result
 * (`toolCallId` links back to the originating call); `assistant` messages
 * may carry the `toolCalls` that produced subsequent `tool` messages.
 */
export interface ChatMessage {
  role: "system" | "user" | "assistant" | "tool";
  content: string;
  /** role === "tool": id of the tool call this message answers. */
  toolCallId?: string;
  /** role === "assistant": tool calls the assistant made. */
  toolCalls?: ProviderToolCall[];
}

export interface ChatRequest {
  systemPrompt: string;
  messages: ChatMessage[];
  /** The current state's allowlisted tool definitions (JSON-schema). */
  tools?: ToolDefinition[];
  maxTokens?: number;
  temperature?: number;
}

export interface ChatResponse {
  /** Assistant text (may be empty when the response is only tool calls). */
  text: string;
  toolCalls: ProviderToolCall[];
}

export interface ChatProvider {
  name: ProviderName;
  model: string;
  chat(request: ChatRequest): Promise<ChatResponse>;
}

export class ProviderError extends Error {
  constructor(
    message: string,
    readonly provider?: ProviderName,
    readonly status?: number,
  ) {
    super(message);
    this.name = "ProviderError";
  }
}

/**
 * POST a JSON body with raw fetch and return the parsed JSON, raising an
 * informative ProviderError on non-2xx responses.
 */
export async function postJson(
  provider: ProviderName,
  url: string,
  headers: Record<string, string>,
  body: Record<string, unknown>,
): Promise<Record<string, unknown>> {
  let response: Response;
  try {
    response = await fetch(url, {
      method: "POST",
      headers: { "content-type": "application/json", ...headers },
      body: JSON.stringify(body),
    });
  } catch (error) {
    throw new ProviderError(
      `${provider} request to ${url} failed: ${error instanceof Error ? error.message : String(error)}`,
      provider,
    );
  }
  const text = await response.text();
  if (!response.ok) {
    const excerpt = text.length > 300 ? `${text.slice(0, 300)}…` : text;
    throw new ProviderError(
      `${provider} API returned HTTP ${response.status}: ${excerpt}`,
      provider,
      response.status,
    );
  }
  try {
    return JSON.parse(text) as Record<string, unknown>;
  } catch {
    throw new ProviderError(
      `${provider} API returned a non-JSON response (HTTP ${response.status}).`,
      provider,
      response.status,
    );
  }
}
