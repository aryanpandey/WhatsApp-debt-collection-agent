/**
 * /api/keys — BYOK key management (local-only, agent mode; 404 in showcase).
 *
 * GET: per provider, the stored keys (masked, AES-GCM decrypted only for
 * masking) plus any env-var key. POST: add a key. DELETE: remove a stored
 * key by id (env-var keys are read-only here).
 */
import { desc, eq } from "drizzle-orm";
import { decryptSecret, encryptSecret } from "@/lib/agent/providers/crypto";
import { isAgentMode } from "@/lib/mode";
import { getDb, maskSecret } from "@/lib/server/runtime";
import { apiKeys } from "@/lib/db/schema";

const BYOK_PROVIDERS = [
  { provider: "anthropic", envVar: "ANTHROPIC_API_KEY" },
  { provider: "openai", envVar: "OPENAI_API_KEY" },
  { provider: "moonshot", envVar: "MOONSHOT_API_KEY" },
] as const;

type ByokProvider = (typeof BYOK_PROVIDERS)[number]["provider"];

function notFound() {
  return Response.json({ error: "Not found" }, { status: 404 });
}

export function GET() {
  if (!isAgentMode()) return notFound();
  const db = getDb();
  const providers = BYOK_PROVIDERS.map(({ provider, envVar }) => {
    const rows = db
      .select()
      .from(apiKeys)
      .where(eq(apiKeys.provider, provider))
      .orderBy(desc(apiKeys.id))
      .all();
    const keys: {
      id: number;
      label: string;
      maskedKey: string;
      source: "db" | "env";
      createdAt: string;
    }[] = rows.map((row) => ({
      id: row.id,
      label: row.label,
      maskedKey: maskSecret(decryptSecret(row.encryptedKeyBlob)),
      source: "db" as const,
      createdAt: row.createdAt,
    }));
    const envValue = process.env[envVar];
    if (envValue) {
      keys.push({
        id: -1,
        label: `${envVar} (environment)`,
        maskedKey: maskSecret(envValue),
        source: "env" as const,
        createdAt: "",
      });
    }
    return { provider, envVar, keys };
  });
  return Response.json({ providers });
}

export async function POST(request: Request) {
  if (!isAgentMode()) return notFound();
  let body: { provider?: unknown; key?: unknown; label?: unknown };
  try {
    body = await request.json();
  } catch {
    return Response.json({ error: "Invalid JSON body." }, { status: 400 });
  }
  const provider = typeof body.provider === "string" ? body.provider : "";
  const key = typeof body.key === "string" ? body.key.trim() : "";
  const label = typeof body.label === "string" ? body.label.trim() : "";
  if (!BYOK_PROVIDERS.some((entry) => entry.provider === provider)) {
    return Response.json(
      { error: "'provider' must be one of: anthropic, openai, moonshot." },
      { status: 400 },
    );
  }
  if (!key) {
    return Response.json({ error: "'key' is required." }, { status: 400 });
  }
  const now = new Date().toISOString();
  const db = getDb();
  const inserted = db
    .insert(apiKeys)
    .values({
      provider,
      encryptedKeyBlob: encryptSecret(key),
      label: label || `${provider} key`,
      createdAt: now,
      updatedAt: now,
    })
    .returning({ id: apiKeys.id })
    .get();
  return Response.json(
    {
      id: inserted.id,
      provider: provider as ByokProvider,
      label: label || `${provider} key`,
      maskedKey: maskSecret(key),
      source: "db",
    },
    { status: 201 },
  );
}

export async function DELETE(request: Request) {
  if (!isAgentMode()) return notFound();
  let body: { id?: unknown };
  try {
    body = await request.json();
  } catch {
    return Response.json({ error: "Invalid JSON body." }, { status: 400 });
  }
  const id = typeof body.id === "number" ? body.id : Number.NaN;
  if (!Number.isInteger(id)) {
    return Response.json({ error: "A numeric 'id' is required." }, { status: 400 });
  }
  const deleted = getDb().delete(apiKeys).where(eq(apiKeys.id, id)).run();
  if (deleted.changes === 0) {
    return Response.json({ error: `No stored key with id ${id}.` }, { status: 404 });
  }
  return Response.json({ deleted: id });
}
