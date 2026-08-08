/**
 * Local-only Ollama provider (Qwen 9B for curation runs).
 *
 * POST http://localhost:11434/api/chat (no auth, stream off). Registered
 * by the router ONLY when ENABLE_LOCAL_QWEN=true — see router.ts.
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

export const OLLAMA_CHAT_URL = "http://localhost:11434/api/chat";
export const DEFAULT_OLLAMA_MODEL = "qwen2.5:9b";

export interface OllamaProviderOptions {
  model?: string;
  /** Overridable for tests. */
  baseUrl?: string;
}

function toOllamaMessages(
  systemPrompt: string,
  messages: ChatMessage[],
): Record<string, unknown>[] {
  const out: Record<string, unknown>[] = [
    { role: "system", content: systemPrompt },
  ];
  for (const message of messages) {
    if (message.role === "system") continue;
    if (message.role === "tool") {
      out.push({ role: "tool", content: message.content });
      continue;
    }
    if (message.role === "assistant") {
      const mapped: Record<string, unknown> = {
        role: "assistant",
        content: message.content,
      };
      if (message.toolCalls && message.toolCalls.length > 0) {
        mapped.tool_calls = message.toolCalls.map((call) => ({
          function: { name: call.name, arguments: call.arguments },
        }));
      }
      out.push(mapped);
      continue;
    }
    out.push({ role: "user", content: message.content });
  }
  return out;
}

function toOllamaTools(tools: ToolDefinition[]): Record<string, unknown>[] {
  return tools.map((tool) => ({
    type: "function",
    function: {
      name: tool.name,
      description: tool.description,
      parameters: tool.parameters,
    },
  }));
}

function parseResponse(json: Record<string, unknown>): ChatResponse {
  const message = json.message as Record<string, unknown> | undefined;
  if (!message) {
    throw new ProviderError("ollama response is missing the message object.", "ollama-local");
  }
  const toolCalls: ProviderToolCall[] = [];
  const rawCalls = message.tool_calls;
  if (Array.isArray(rawCalls)) {
    rawCalls.forEach((raw, index) => {
      const fn = (raw as Record<string, unknown>).function as
        | Record<string, unknown>
        | undefined;
      toolCalls.push({
        // Ollama does not return tool-call ids — synthesize stable ones.
        id: `ollama_call_${index}`,
        name: String(fn?.name ?? ""),
        arguments:
          fn?.arguments && typeof fn.arguments === "object"
            ? (fn.arguments as Record<string, unknown>)
            : {},
      });
    });
  }
  return {
    text: typeof message.content === "string" ? message.content.trim() : "",
    toolCalls,
  };
}

export function createOllamaLocalProvider(
  options: OllamaProviderOptions = {},
): ChatProvider {
  const model = options.model ?? DEFAULT_OLLAMA_MODEL;
  const baseUrl = options.baseUrl ?? OLLAMA_CHAT_URL;
  return {
    name: "ollama-local",
    model,
    async chat(request: ChatRequest): Promise<ChatResponse> {
      const body: Record<string, unknown> = {
        model,
        stream: false,
        messages: toOllamaMessages(request.systemPrompt, request.messages),
      };
      if (request.tools && request.tools.length > 0) {
        body.tools = toOllamaTools(request.tools);
      }
      if (request.temperature !== undefined) {
        body.options = { temperature: request.temperature };
      }
      const json = await postJson("ollama-local", baseUrl, {}, body);
      return parseResponse(json);
    },
  };
}
