"use client";

/**
 * BYOK settings UI (agent mode): add/list/delete provider API keys against
 * /api/keys, plus explainers on subscription-vs-API access and the
 * ENABLE_LOCAL_QWEN flag.
 */
import { useCallback, useEffect, useState } from "react";

interface StoredKey {
  id: number;
  label: string;
  maskedKey: string;
  source: "db" | "env";
  createdAt: string;
}

interface ProviderKeys {
  provider: string;
  envVar: string;
  keys: StoredKey[];
}

const PROVIDER_LABELS: Record<string, string> = {
  anthropic: "Anthropic (Claude)",
  openai: "OpenAI (GPT)",
  moonshot: "Moonshot (Kimi)",
};

async function readError(response: Response): Promise<string> {
  try {
    const payload = (await response.json()) as { error?: string };
    return payload.error ?? `Request failed (HTTP ${response.status}).`;
  } catch {
    return `Request failed (HTTP ${response.status}).`;
  }
}

export default function SettingsClient() {
  const [providers, setProviders] = useState<ProviderKeys[]>([]);
  const [provider, setProvider] = useState("anthropic");
  const [apiKey, setApiKey] = useState("");
  const [label, setLabel] = useState("");
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const load = useCallback(async () => {
    const response = await fetch("/api/keys");
    if (!response.ok) throw new Error(await readError(response));
    const payload = (await response.json()) as { providers: ProviderKeys[] };
    setProviders(payload.providers);
  }, []);

  useEffect(() => {
    load().catch((err: Error) => setError(err.message));
  }, [load]);

  async function addKey() {
    if (!apiKey.trim()) return;
    setSaving(true);
    setError(null);
    setNotice(null);
    try {
      const response = await fetch("/api/keys", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ provider, key: apiKey.trim(), label: label.trim() }),
      });
      if (!response.ok) throw new Error(await readError(response));
      setApiKey("");
      setLabel("");
      setNotice("Key stored (AES-256-GCM encrypted at rest).");
      await load();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setSaving(false);
    }
  }

  async function deleteKey(id: number) {
    setError(null);
    setNotice(null);
    try {
      const response = await fetch("/api/keys", {
        method: "DELETE",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ id }),
      });
      if (!response.ok) throw new Error(await readError(response));
      setNotice("Key deleted.");
      await load();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  }

  return (
    <div className="mx-auto w-full max-w-3xl px-6 py-8">
      <h1 className="text-xl font-semibold text-zinc-900">Settings — API keys (BYOK)</h1>
      <p className="mt-1 text-sm text-zinc-500">
        Keys are stored only in the local SQLite database, encrypted with AES-256-GCM
        (set <code className="rounded bg-zinc-100 px-1">KEY_ENCRYPTION_SECRET</code> before
        storing real keys). Nothing leaves this machine except calls to the provider itself.
      </p>

      <div className="mt-4 rounded-lg border border-amber-200 bg-amber-50 p-4 text-sm text-amber-900">
        <strong>A subscription is not an API key.</strong> Consumer plans like Claude
        Pro/Max and ChatGPT Plus do <strong>not</strong> include API access — you need a
        pay-per-token key from the provider&apos;s developer console
        (console.anthropic.com, platform.openai.com, platform.moonshot.ai). The agent
        picks the first configured provider in order: anthropic → openai → moonshot;
        keys stored here take precedence over environment variables.
      </div>

      <div className="mt-3 rounded-lg border border-zinc-200 bg-white p-4 text-sm text-zinc-700">
        <strong>Local Qwen (optional).</strong> A local-only provider running Qwen 9B via
        Ollama is available for curation runs. It stays disabled unless you set{" "}
        <code className="rounded bg-zinc-100 px-1">ENABLE_LOCAL_QWEN=true</code> in{" "}
        <code className="rounded bg-zinc-100 px-1">.env</code> — the provider router
        hard-refuses it otherwise, and it never runs on the deployed showcase.
      </div>

      {error && (
        <div className="mt-4 rounded-lg border border-rose-200 bg-rose-50 px-4 py-2 text-sm text-rose-700">
          {error}
        </div>
      )}
      {notice && (
        <div className="mt-4 rounded-lg border border-emerald-200 bg-emerald-50 px-4 py-2 text-sm text-emerald-700">
          {notice}
        </div>
      )}

      <section className="mt-6 rounded-lg border border-zinc-200 bg-white p-4">
        <h2 className="text-sm font-semibold text-zinc-900">Add a key</h2>
        <div className="mt-3 grid grid-cols-1 gap-3 sm:grid-cols-[160px_1fr_1fr_auto]">
          <select
            value={provider}
            onChange={(event) => setProvider(event.target.value)}
            className="rounded-md border border-zinc-300 px-3 py-2 text-sm"
          >
            <option value="anthropic">Anthropic</option>
            <option value="openai">OpenAI</option>
            <option value="moonshot">Moonshot</option>
          </select>
          <input
            type="password"
            value={apiKey}
            onChange={(event) => setApiKey(event.target.value)}
            placeholder="sk-…"
            className="rounded-md border border-zinc-300 px-3 py-2 text-sm"
          />
          <input
            value={label}
            onChange={(event) => setLabel(event.target.value)}
            placeholder="Label (e.g. personal, work)"
            className="rounded-md border border-zinc-300 px-3 py-2 text-sm"
          />
          <button
            onClick={addKey}
            disabled={saving || !apiKey.trim()}
            className="rounded-md bg-emerald-600 px-4 py-2 text-sm font-medium text-white hover:bg-emerald-700 disabled:bg-zinc-300"
          >
            {saving ? "Saving…" : "Add key"}
          </button>
        </div>
      </section>

      <section className="mt-6 space-y-4">
        {providers.map((entry) => (
          <div key={entry.provider} className="rounded-lg border border-zinc-200 bg-white p-4">
            <div className="flex items-center justify-between">
              <h2 className="text-sm font-semibold text-zinc-900">
                {PROVIDER_LABELS[entry.provider] ?? entry.provider}
              </h2>
              <span className="text-xs text-zinc-400">env: {entry.envVar}</span>
            </div>
            {entry.keys.length === 0 && (
              <p className="mt-2 text-sm text-zinc-400">No key configured.</p>
            )}
            <ul className="mt-2 space-y-2">
              {entry.keys.map((key) => (
                <li
                  key={`${key.source}-${key.id}`}
                  className="flex items-center justify-between rounded-md border border-zinc-100 bg-zinc-50 px-3 py-2 text-sm"
                >
                  <div>
                    <span className="font-medium text-zinc-800">{key.label}</span>
                    <span className="ml-2 font-mono text-xs text-zinc-500">{key.maskedKey}</span>
                    <span
                      className={`ml-2 rounded-full px-2 py-0.5 text-[10px] font-medium ${
                        key.source === "env"
                          ? "bg-sky-100 text-sky-700"
                          : "bg-zinc-200 text-zinc-600"
                      }`}
                    >
                      {key.source === "env" ? "environment" : "stored"}
                    </span>
                  </div>
                  {key.source === "db" && (
                    <button
                      onClick={() => deleteKey(key.id)}
                      className="text-xs font-medium text-rose-600 hover:text-rose-800"
                    >
                      Delete
                    </button>
                  )}
                </li>
              ))}
            </ul>
          </div>
        ))}
      </section>
    </div>
  );
}
