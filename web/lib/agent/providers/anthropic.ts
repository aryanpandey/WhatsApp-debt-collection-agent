/**
 * Anthropic Messages API provider (raw fetch, no SDK).
 *
 * POST https://api.anthropic.com/v1/messages with `x-api-key` and
 * `anthropic-version: 2023-06-01`. Tools are passed as the native `tools`
 * array (`input_schema`); `tool_use` content blocks are parsed back into
 * normalized ProviderToolCalls.
 */
import type { ToolDefinition } from "../tools/registry";
import {
  postJson,
  ProviderError,
  type ChatMessage,
  type ChatProvider,
  type ChatRequest,
  type ChatResponse,
  type ProviderToolCall,
} from "./types";

export const ANTHROPIC_MESSAGES_URL = "https://api.anthropic.com/v1/messages";
export const ANTHROPIC_VERSION = "2023-06-01";
export const DEFAULT_ANTHROPIC_MODEL = "claude-sonnet-4-5";

export interface AnthropicProviderOptions {
  apiKey: string;
  model?: string;
  /** Overridable for tests. */
  baseUrl?: string;
}

type AnthropicContentBlock = Record<string, unknown>;

function toAnthropicMessages(
  messages: ChatMessage[],
): { role: "user" | "assistant"; content: string | AnthropicContentBlock[] }[] {
  const out: { role: "user" | "assistant"; content: string | AnthropicContentBlock[] }[] = [];
  for (const message of messages) {
    if (message.role === "system") continue; // carried via the system prompt
    if (message.role === "tool") {
      const block: AnthropicContentBlock = {
        type: "tool_result",
        tool_use_id: message.toolCallId,
        content: message.content,
      };
      // Merge consecutive tool results into a single user message.
      const last = out[out.length - 1];
      if (last && last.role === "user" && Array.isArray(last.content)) {
        last.content.push(block);
      } else {
        out.push({ role: "user", content: [block] });
      }
      continue;
    }
    if (message.role === "assistant") {
      if (message.toolCalls && message.toolCalls.length > 0) {
        const blocks: AnthropicContentBlock[] = [];
        if (message.content) blocks.push({ type: "text", text: message.content });
        for (const call of message.toolCalls) {
          blocks.push({
            type: "tool_use",
            id: call.id,
            name: call.name,
            input: call.arguments,
          });
        }
        out.push({ role: "assistant", content: blocks });
      } else {
        out.push({ role: "assistant", content: message.content });
      }
      continue;
    }
    out.push({ role: "user", content: message.content });
  }
  return out;
}

function toAnthropicTools(tools: ToolDefinition[]): Record<string, unknown>[] {
  return tools.map((tool) => ({
    name: tool.name,
    description: tool.description,
    input_schema: tool.parameters,
  }));
}

function parseResponse(json: Record<string, unknown>): ChatResponse {
  const content = json.content;
  if (!Array.isArray(content)) {
    throw new ProviderError("anthropic response is missing the content array.", "anthropic");
  }
  const textParts: string[] = [];
  const toolCalls: ProviderToolCall[] = [];
  for (const block of content as AnthropicContentBlock[]) {
    if (block.type === "text" && typeof block.text === "string") {
      textParts.push(block.text);
    } else if (block.type === "tool_use") {
      toolCalls.push({
        id: String(block.id ?? ""),
        name: String(block.name ?? ""),
        arguments:
          block.input && typeof block.input === "object"
            ? (block.input as Record<string, unknown>)
            : {},
      });
    }
  }
  return { text: textParts.join("\n").trim(), toolCalls };
}

export function createAnthropicProvider(
  options: AnthropicProviderOptions,
): ChatProvider {
  const model = options.model ?? DEFAULT_ANTHROPIC_MODEL;
  const baseUrl = options.baseUrl ?? ANTHROPIC_MESSAGES_URL;
  return {
    name: "anthropic",
    model,
    async chat(request: ChatRequest): Promise<ChatResponse> {
      const body: Record<string, unknown> = {
        model,
        max_tokens: request.maxTokens ?? 1024,
        system: request.systemPrompt,
        messages: toAnthropicMessages(request.messages),
      };
      if (request.temperature !== undefined) body.temperature = request.temperature;
      if (request.tools && request.tools.length > 0) {
        body.tools = toAnthropicTools(request.tools);
      }
      const json = await postJson("anthropic", baseUrl, {
        "x-api-key": options.apiKey,
        "anthropic-version": ANTHROPIC_VERSION,
      }, body);
      return parseResponse(json);
    },
  };
}
