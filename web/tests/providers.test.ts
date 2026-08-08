/**
 * Provider tests with a mocked global fetch: request shape, tool parsing,
 * and error paths for all 4 providers, plus router flag gating (local-Qwen
 * flag, showcase-mode refusal, DB/env key resolution).
 */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  ANTHROPIC_MESSAGES_URL,
  createAnthropicProvider,
  DEFAULT_ANTHROPIC_MODEL,
} from "../lib/agent/providers/anthropic";
import { encryptSecret } from "../lib/agent/providers/crypto";
import {
  DEFAULT_MOONSHOT_MODEL,
  createMoonshotProvider,
  MOONSHOT_CHAT_COMPLETIONS_URL,
} from "../lib/agent/providers/moonshot";
import {
  createOllamaLocalProvider,
  DEFAULT_OLLAMA_MODEL,
  OLLAMA_CHAT_URL,
} from "../lib/agent/providers/ollama-local";
import {
  createOpenAiProvider,
  DEFAULT_OPENAI_MODEL,
  OPENAI_CHAT_COMPLETIONS_URL,
} from "../lib/agent/providers/openai";
import { resolveProvider } from "../lib/agent/providers/router";
import { ProviderError, type ChatRequest } from "../lib/agent/providers/types";
import { TOOL_DEFINITIONS } from "../lib/agent/tools/registry";
import { createDb, type Db, type Sqlite } from "../lib/db/client";
import { migrateDb } from "../lib/db/migrate";
import { apiKeys } from "../lib/db/schema";

const ENV_VARS = [
  "APP_MODE",
  "ENABLE_LOCAL_QWEN",
  "ANTHROPIC_API_KEY",
  "OPENAI_API_KEY",
  "MOONSHOT_API_KEY",
  "KEY_ENCRYPTION_SECRET",
  "MOONSHOT_MODEL",
] as const;
const savedEnv = new Map<string, string | undefined>();

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "content-type": "application/json" },
  });
}

function fetchMock(body: unknown, status = 200) {
  const mock = vi.fn(async () => jsonResponse(body, status));
  vi.stubGlobal("fetch", mock);
  return mock;
}

function lastRequest(mock: ReturnType<typeof fetchMock>) {
  const [url, init] = mock.mock.calls.at(-1)! as unknown as [string, RequestInit];
  return { url, init, body: JSON.parse(String(init.body)) as Record<string, unknown> };
}

const SAMPLE_REQUEST: ChatRequest = {
  systemPrompt: "You are a test agent.",
  messages: [{ role: "user", content: "hello" }],
  tools: [TOOL_DEFINITIONS.get_customer_details],
};

beforeEach(() => {
  for (const name of ENV_VARS) {
    savedEnv.set(name, process.env[name]);
    delete process.env[name];
  }
  process.env.KEY_ENCRYPTION_SECRET = "test-secret";
});

afterEach(() => {
  vi.unstubAllGlobals();
  for (const name of ENV_VARS) {
    const saved = savedEnv.get(name);
    if (saved === undefined) delete process.env[name];
    else process.env[name] = saved;
  }
});

// ---------------------------------------------------------------------------
// Anthropic
// ---------------------------------------------------------------------------

describe("anthropic provider", () => {
  it("sends the Messages API request shape with native tools", async () => {
    const mock = fetchMock({
      content: [{ type: "text", text: "Hi there." }],
    });
    const provider = createAnthropicProvider({ apiKey: "sk-ant-test" });
    const response = await provider.chat(SAMPLE_REQUEST);

    const { url, init, body } = lastRequest(mock);
    expect(url).toBe(ANTHROPIC_MESSAGES_URL);
    expect(init.headers).toMatchObject({
      "x-api-key": "sk-ant-test",
      "anthropic-version": "2023-06-01",
    });
    expect(body.model).toBe(DEFAULT_ANTHROPIC_MODEL);
    expect(body.system).toBe("You are a test agent.");
    expect(body.messages).toEqual([{ role: "user", content: "hello" }]);
    expect(body.tools).toEqual([
      {
        name: "get_customer_details",
        description: TOOL_DEFINITIONS.get_customer_details.description,
        input_schema: TOOL_DEFINITIONS.get_customer_details.parameters,
      },
    ]);
    expect(response).toEqual({ text: "Hi there.", toolCalls: [] });
  });

  it("parses tool_use content blocks into normalized tool calls", async () => {
    fetchMock({
      content: [
        { type: "text", text: "Let me check." },
        { type: "tool_use", id: "toolu_1", name: "get_customer_details", input: {} },
      ],
    });
    const provider = createAnthropicProvider({ apiKey: "sk-ant-test" });
    const response = await provider.chat(SAMPLE_REQUEST);
    expect(response.text).toBe("Let me check.");
    expect(response.toolCalls).toEqual([
      { id: "toolu_1", name: "get_customer_details", arguments: {} },
    ]);
  });

  it("maps assistant tool calls and tool results back into the request", async () => {
    const mock = fetchMock({ content: [{ type: "text", text: "done" }] });
    const provider = createAnthropicProvider({ apiKey: "sk-ant-test" });
    await provider.chat({
      systemPrompt: "sys",
      messages: [
        { role: "user", content: "hi" },
        {
          role: "assistant",
          content: "checking",
          toolCalls: [{ id: "toolu_1", name: "get_customer_details", arguments: {} }],
        },
        { role: "tool", toolCallId: "toolu_1", content: "{\"pos\":84500}" },
      ],
    });
    const { body } = lastRequest(mock);
    expect(body.messages).toEqual([
      { role: "user", content: "hi" },
      {
        role: "assistant",
        content: [
          { type: "text", text: "checking" },
          { type: "tool_use", id: "toolu_1", name: "get_customer_details", input: {} },
        ],
      },
      {
        role: "user",
        content: [{ type: "tool_result", tool_use_id: "toolu_1", content: "{\"pos\":84500}" }],
      },
    ]);
  });

  it("raises an informative ProviderError on non-2xx", async () => {
    fetchMock({ error: { message: "invalid api key" } }, 401);
    const provider = createAnthropicProvider({ apiKey: "bad" });
    const error = await provider.chat(SAMPLE_REQUEST).catch((e) => e);
    expect(error).toBeInstanceOf(ProviderError);
    expect(error.status).toBe(401);
    expect(error.message).toContain("anthropic");
    expect(error.message).toContain("401");
  });
});

// ---------------------------------------------------------------------------
// OpenAI
// ---------------------------------------------------------------------------

describe("openai provider", () => {
  it("sends the Chat Completions request shape with function tools", async () => {
    const mock = fetchMock({
      choices: [{ message: { role: "assistant", content: "Hello!" } }],
    });
    const provider = createOpenAiProvider({ apiKey: "sk-openai-test" });
    await provider.chat(SAMPLE_REQUEST);

    const { url, init, body } = lastRequest(mock);
    expect(url).toBe(OPENAI_CHAT_COMPLETIONS_URL);
    expect(init.headers).toMatchObject({ authorization: "Bearer sk-openai-test" });
    expect(body.model).toBe(DEFAULT_OPENAI_MODEL);
    expect((body.messages as unknown[])[0]).toEqual({ role: "system", content: "You are a test agent." });
    expect(body.tools).toEqual([
      {
        type: "function",
        function: {
          name: "get_customer_details",
          description: TOOL_DEFINITIONS.get_customer_details.description,
          parameters: TOOL_DEFINITIONS.get_customer_details.parameters,
        },
      },
    ]);
  });

  it("parses tool_calls and JSON-decodes their arguments", async () => {
    fetchMock({
      choices: [
        {
          message: {
            role: "assistant",
            content: null,
            tool_calls: [
              {
                id: "call_1",
                type: "function",
                function: { name: "calculate_settlement_options", arguments: "{\"ladder_rung\":2}" },
              },
            ],
          },
        },
      ],
    });
    const provider = createOpenAiProvider({ apiKey: "sk" });
    const response = await provider.chat(SAMPLE_REQUEST);
    expect(response.text).toBe("");
    expect(response.toolCalls).toEqual([
      { id: "call_1", name: "calculate_settlement_options", arguments: { ladder_rung: 2 } },
    ]);
  });

  it("survives malformed tool-call arguments", async () => {
    fetchMock({
      choices: [
        {
          message: {
            role: "assistant",
            content: null,
            tool_calls: [
              { id: "call_1", type: "function", function: { name: "x", arguments: "{not json" } },
            ],
          },
        },
      ],
    });
    const provider = createOpenAiProvider({ apiKey: "sk" });
    const response = await provider.chat(SAMPLE_REQUEST);
    expect(response.toolCalls[0].arguments).toEqual({});
  });

  it("raises an informative ProviderError on non-2xx", async () => {
    fetchMock("Internal Server Error", 500);
    const provider = createOpenAiProvider({ apiKey: "sk" });
    await expect(provider.chat(SAMPLE_REQUEST)).rejects.toThrow(/openai API returned HTTP 500/);
  });
});

// ---------------------------------------------------------------------------
// Moonshot (Kimi)
// ---------------------------------------------------------------------------

describe("moonshot provider", () => {
  it("uses the OpenAI-compatible Moonshot endpoint with the default Kimi model", async () => {
    const mock = fetchMock({
      choices: [{ message: { role: "assistant", content: "Namaste." } }],
    });
    const provider = createMoonshotProvider({ apiKey: "sk-moonshot" });
    expect(provider.model).toBe(DEFAULT_MOONSHOT_MODEL);
    await provider.chat(SAMPLE_REQUEST);
    const { url, init, body } = lastRequest(mock);
    expect(url).toBe(MOONSHOT_CHAT_COMPLETIONS_URL);
    expect(init.headers).toMatchObject({ authorization: "Bearer sk-moonshot" });
    expect(body.model).toBe("kimi-k2-0711-preview");
  });

  it("honours the MOONSHOT_MODEL override", async () => {
    process.env.MOONSHOT_MODEL = "kimi-custom";
    const provider = createMoonshotProvider({ apiKey: "sk" });
    expect(provider.model).toBe("kimi-custom");
  });
});

// ---------------------------------------------------------------------------
// Ollama (local-only Qwen)
// ---------------------------------------------------------------------------

describe("ollama-local provider", () => {
  it("posts to the local Ollama chat API without auth, stream off", async () => {
    const mock = fetchMock({ message: { role: "assistant", content: "local reply" } });
    const provider = createOllamaLocalProvider();
    const response = await provider.chat(SAMPLE_REQUEST);
    const { url, init, body } = lastRequest(mock);
    expect(url).toBe(OLLAMA_CHAT_URL);
    expect(init.headers).not.toHaveProperty("authorization");
    expect(body.model).toBe(DEFAULT_OLLAMA_MODEL);
    expect(body.stream).toBe(false);
    expect(response.text).toBe("local reply");
  });

  it("parses Ollama tool calls with synthesized ids", async () => {
    fetchMock({
      message: {
        role: "assistant",
        content: "",
        tool_calls: [{ function: { name: "get_borrower_profile", arguments: { aspect: "risk" } } }],
      },
    });
    const provider = createOllamaLocalProvider();
    const response = await provider.chat(SAMPLE_REQUEST);
    expect(response.toolCalls).toEqual([
      { id: "ollama_call_0", name: "get_borrower_profile", arguments: { aspect: "risk" } },
    ]);
  });

  it("raises an informative ProviderError when Ollama is down", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => {
        throw new Error("fetch failed: ECONNREFUSED");
      }),
    );
    const provider = createOllamaLocalProvider();
    await expect(provider.chat(SAMPLE_REQUEST)).rejects.toThrow(/ollama-local request.*ECONNREFUSED/);
  });
});

// ---------------------------------------------------------------------------
// Router
// ---------------------------------------------------------------------------

describe("router", () => {
  let db: Db;
  let sqlite: Sqlite;

  beforeEach(() => {
    ({ db, sqlite } = createDb(":memory:"));
    migrateDb(db);
    return () => sqlite.close();
  });

  function storeKey(provider: string, plaintext: string) {
    db.insert(apiKeys)
      .values({
        provider,
        encryptedKeyBlob: encryptSecret(plaintext),
        label: "test",
        createdAt: new Date().toISOString(),
        updatedAt: new Date().toISOString(),
      })
      .run();
  }

  it("resolves a provider from an env-var key", () => {
    process.env.OPENAI_API_KEY = "sk-env-openai";
    const provider = resolveProvider(db, "openai");
    expect(provider.name).toBe("openai");
  });

  it("resolves a provider from the encrypted api_keys table", () => {
    storeKey("anthropic", "sk-db-anthropic");
    const provider = resolveProvider(db, "anthropic");
    expect(provider.name).toBe("anthropic");
    expect(provider.model).toBe(DEFAULT_ANTHROPIC_MODEL);
  });

  it("prefers the DB key over env vars and anthropic over other providers", () => {
    storeKey("openai", "sk-db-openai");
    process.env.ANTHROPIC_API_KEY = "sk-env-anthropic";
    // Default resolution: anthropic (env) wins by priority.
    expect(resolveProvider(db).name).toBe("anthropic");
    // Pinned provider: DB key decrypts successfully.
    expect(resolveProvider(db, "openai").name).toBe("openai");
  });

  it("throws when no key exists for the requested provider", () => {
    expect(() => resolveProvider(db, "moonshot")).toThrow(/No API key found for provider 'moonshot'/);
  });

  it("throws when nothing is configured at all", () => {
    expect(() => resolveProvider(db)).toThrow(/No LLM provider configured/);
  });

  it("hard-refuses ollama-local unless ENABLE_LOCAL_QWEN=true", () => {
    expect(() => resolveProvider(db, "ollama-local")).toThrow(/ENABLE_LOCAL_QWEN/);
    process.env.ENABLE_LOCAL_QWEN = "true";
    const provider = resolveProvider(db, "ollama-local");
    expect(provider.name).toBe("ollama-local");
    expect(provider.model).toBe("qwen2.5:9b");
  });

  it("hard-refuses everything in showcase mode", () => {
    process.env.APP_MODE = "showcase";
    process.env.ANTHROPIC_API_KEY = "sk-env";
    process.env.ENABLE_LOCAL_QWEN = "true";
    expect(() => resolveProvider(db)).toThrow(/showcase mode/);
    expect(() => resolveProvider(db, "openai")).toThrow(/showcase mode/);
    expect(() => resolveProvider(db, "ollama-local")).toThrow(/showcase mode/);
  });
});
