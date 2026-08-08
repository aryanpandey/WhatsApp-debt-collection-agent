/**
 * OpenAI Chat Completions provider (raw fetch, no SDK).
 *
 * POST {baseUrl}/chat/completions with Bearer auth. Tools are passed as
 * `{type: "function", function: {name, description, parameters}}` and
 * `tool_calls` on the assistant message are parsed back into normalized
 * ProviderToolCalls. The OpenAI-compatible core is shared with the
 * Kimi/Moonshot provider.
 */
import type { ToolDefinition } from "../tools/registry";
import {
  postJson,
  ProviderError,
  type ChatMessage,
  type ChatProvider,
  type ChatRequest,
  type ChatResponse,
  type ProviderName,
  type ProviderToolCall,
} from "./types";

export const OPENAI_CHAT_COMPLETIONS_URL =
  "https://api.openai.com/v1/chat/completions";
export const DEFAULT_OPENAI_MODEL = "gpt-4.1";

export interface OpenAiCompatibleProviderOptions {
  apiKey: string;
  model?: string;
  /** Overridable for tests. */
  baseUrl?: string;
}

function toOpenAiMessages(
  systemPrompt: string,
  messages: ChatMessage[],
): Record<string, unknown>[] {
  const out: Record<string, unknown>[] = [
    { role: "system", content: systemPrompt },
  ];
  for (const message of messages) {
    if (message.role === "system") continue; // carried via the system prompt
    if (message.role === "tool") {
      out.push({
        role: "tool",
        tool_call_id: message.toolCallId,
        content: message.content,
      });
      continue;
    }
    if (message.role === "assistant") {
      const mapped: Record<string, unknown> = {
        role: "assistant",
        content: message.content || null,
      };
      if (message.toolCalls && message.toolCalls.length > 0) {
        mapped.tool_calls = message.toolCalls.map((call) => ({
          id: call.id,
          type: "function",
          function: {
            name: call.name,
            arguments: JSON.stringify(call.arguments),
          },
        }));
      }
      out.push(mapped);
      continue;
    }
    out.push({ role: "user", content: message.content });
  }
  return out;
}

function toOpenAiTools(tools: ToolDefinition[]): Record<string, unknown>[] {
  return tools.map((tool) => ({
    type: "function",
    function: {
      name: tool.name,
      description: tool.description,
      parameters: tool.parameters,
    },
  }));
}

function parseResponse(provider: ProviderName, json: Record<string, unknown>): ChatResponse {
  const choices = json.choices;
  if (!Array.isArray(choices) || choices.length === 0) {
    throw new ProviderError(`${provider} response is missing choices.`, provider);
  }
  const message = (choices[0] as Record<string, unknown>).message as
    | Record<string, unknown>
    | undefined;
  if (!message) {
    throw new ProviderError(`${provider} response is missing the assistant message.`, provider);
  }
  const toolCalls: ProviderToolCall[] = [];
  const rawCalls = message.tool_calls;
  if (Array.isArray(rawCalls)) {
    for (const raw of rawCalls as Record<string, unknown>[]) {
      const fn = raw.function as Record<string, unknown> | undefined;
      let args: Record<string, unknown> = {};
      if (typeof fn?.arguments === "string") {
        try {
          const parsed = JSON.parse(fn.arguments) as unknown;
          if (parsed && typeof parsed === "object") {
            args = parsed as Record<string, unknown>;
          }
        } catch {
          // Malformed tool arguments — surface as empty rather than failing the turn.
        }
      }
      toolCalls.push({
        id: String(raw.id ?? ""),
        name: String(fn?.name ?? ""),
        arguments: args,
      });
    }
  }
  return {
    text: typeof message.content === "string" ? message.content.trim() : "",
    toolCalls,
  };
}

/** Shared OpenAI-compatible chat provider core (OpenAI + Kimi/Moonshot). */
export function createOpenAiCompatibleProvider(
  provider: ProviderName,
  defaultBaseUrl: string,
  defaultModel: string,
  options: OpenAiCompatibleProviderOptions,
): ChatProvider {
  const model = options.model ?? defaultModel;
  const baseUrl = options.baseUrl ?? defaultBaseUrl;
  return {
    name: provider,
    model,
    async chat(request: ChatRequest): Promise<ChatResponse> {
      const body: Record<string, unknown> = {
        model,
        messages: toOpenAiMessages(request.systemPrompt, request.messages),
      };
      if (request.maxTokens !== undefined) body.max_tokens = request.maxTokens;
      if (request.temperature !== undefined) body.temperature = request.temperature;
      if (request.tools && request.tools.length > 0) {
        body.tools = toOpenAiTools(request.tools);
      }
      const json = await postJson(provider, baseUrl, {
        authorization: `Bearer ${options.apiKey}`,
      }, body);
      return parseResponse(provider, json);
    },
  };
}

export function createOpenAiProvider(
  options: OpenAiCompatibleProviderOptions,
): ChatProvider {
  return createOpenAiCompatibleProvider(
    "openai",
    OPENAI_CHAT_COMPLETIONS_URL,
    DEFAULT_OPENAI_MODEL,
    options,
  );
}
