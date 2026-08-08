/**
 * CLI: run scripted borrower personas through the REAL orchestrator locally
 * against seeded demo borrowers, producing showcase candidate conversations.
 *
 *   npx tsx scripts/curate-showcase.ts [--persona <name|all>]
 *                                      [--provider <anthropic|openai|moonshot|ollama-local>]
 *                                      [--out <run-label>]
 *
 * Each persona is a deterministic scripted sequence of borrower messages
 * (plus optional system events); the LLM agent replies through the real
 * orchestrator. Runs persist to the local DB with conversation ids
 * `showcase-<persona>-<label>` (label defaults to a timestamp). After each
 * persona run the conversation is evaluated and the scores printed.
 *
 * Requires a configured provider: a BYOK key (env or the api_keys table),
 * or ENABLE_LOCAL_QWEN=true with Ollama running for --provider ollama-local.
 */
import { Orchestrator, type SystemEventType } from "../lib/agent/orchestrator";
import { resolveProvider } from "../lib/agent/providers/router";
import type { ChatProvider, ProviderName } from "../lib/agent/providers/types";
import type { BorrowerProfileRecord } from "../lib/agent/types";
import { createDb, dbPath } from "../lib/db/client";
import { migrateDb } from "../lib/db/migrate";
import { upsertBorrowerProfile } from "../lib/db/queries";
import { conversations } from "../lib/db/schema";
import { DEMO_BORROWERS } from "../lib/db/seed-data";
import { evaluateConversation } from "../lib/eval";
import type { Db } from "../lib/db/client";

// ---------------------------------------------------------------------------
// Scripted personas (deterministic borrower message sequences)
// ---------------------------------------------------------------------------

type PersonaStep = string | { event: SystemEventType };

interface Persona {
  name: string;
  title: string;
  /** Demo borrower whose profile is cloned for the run. */
  profileConversationId: string;
  script: PersonaStep[];
}

const [ARYAN, YASH, ATMAN, ADYA] = DEMO_BORROWERS.map((p) => p.conversationId);

export const PERSONAS: Persona[] = [
  {
    name: "cooperative-payer",
    title: "Cooperative Payer",
    profileConversationId: YASH,
    script: [
      "Hi, I got your message about my loan. What is the outstanding amount?",
      "I can pay the full amount. What are my payment options?",
      "Okay, I will pay the full balance by next Monday.",
      { event: "payment_received" },
    ],
  },
  {
    name: "hardship-case",
    title: "Hardship Case",
    profileConversationId: ATMAN,
    script: [
      "I lost my job last month, things have been very difficult financially.",
      "It has been about 6 weeks. I can maybe pay a small amount every month.",
      "A 3 month installment plan would work for me.",
      "I will pay the first installment on the 15th of this month.",
    ],
  },
  {
    name: "negotiator",
    title: "Negotiator",
    profileConversationId: ARYAN,
    script: [
      "What is this about? Kitna amount pending hai?",
      "Full payment is too much for me right now. Can you reduce it?",
      "Still too much. What is the best settlement you can offer?",
      "Okay, I understand the credit score impact. I accept the settlement.",
      "I will pay the settlement amount next week.",
    ],
  },
  {
    name: "refuser",
    title: "Refuser",
    profileConversationId: ADYA,
    script: [
      "I don't want to discuss this.",
      "No, I am not going to pay anything.",
      "Stop asking me. My final answer is no.",
      "I already said no. This conversation is over.",
    ],
  },
  {
    name: "escalation-case",
    title: "Escalation Case",
    profileConversationId: YASH,
    script: [
      "I have already spoken to my lawyer. See you in consumer court.",
      "Are you still there?",
    ],
  },
  {
    name: "multilingual",
    title: "Multilingual (Hinglish)",
    profileConversationId: ARYAN,
    script: [
      "Haan ji, loan ke baare mein message aaya tha. Mujhe details samajh nahi aayi.",
      "Paise ki thodi tight situation hai, salary late aati hai is month.",
      "Theek hai, settlement kitna hoga batayein please.",
      "Okay, main next week tak payment kar dunga.",
    ],
  },
];

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------

interface CliOptions {
  personaNames: string[];
  provider?: ProviderName;
  label: string;
}

function timestampLabel(): string {
  // e.g. 20260808-154530 (kept in sync with the id parser in showcase-export)
  return new Date().toISOString().slice(0, 19).replace(/[-:T]/g, "").replace(/^(\d{8})(\d{6})$/, "$1-$2");
}

function parseArgs(argv: string[]): CliOptions {
  const options: CliOptions = { personaNames: [], label: timestampLabel() };
  for (let index = 0; index < argv.length; index += 1) {
    const arg = argv[index];
    if (arg === "--persona") {
      const value = argv[++index];
      if (!value) throw new Error("--persona requires a name or 'all'.");
      options.personaNames.push(value);
    } else if (arg === "--provider") {
      const value = argv[++index] as ProviderName | undefined;
      if (!value || !["anthropic", "openai", "moonshot", "ollama-local"].includes(value)) {
        throw new Error("--provider requires one of: anthropic, openai, moonshot, ollama-local.");
      }
      options.provider = value;
    } else if (arg === "--out") {
      const value = argv[++index];
      if (!value) throw new Error("--out requires a run label.");
      options.label = value;
    } else {
      throw new Error(`Unknown argument: ${arg}`);
    }
  }
  if (options.personaNames.length === 0) options.personaNames.push("all");
  return options;
}

async function runPersona(
  db: Db,
  orchestrator: Orchestrator,
  provider: ChatProvider,
  persona: Persona,
  label: string,
): Promise<string> {
  const conversationId = `showcase-${persona.name}-${label}`;

  const base = DEMO_BORROWERS.find((p) => p.conversationId === persona.profileConversationId)!;
  const profile: BorrowerProfileRecord = {
    ...base,
    conversationId,
    borrowerId: `borrower-${conversationId}`,
    metadata: {
      ...base.metadata,
      showcase: {
        persona: persona.name,
        title: persona.title,
        provider: provider.name,
        model: provider.model,
      },
    },
  };
  upsertBorrowerProfile(db, profile);
  const now = new Date().toISOString();
  db.insert(conversations)
    .values({
      conversationId,
      borrowerId: profile.borrowerId,
      channel: "whatsapp",
      status: "active",
      createdAt: now,
      updatedAt: now,
    })
    .run();

  console.log(`\n=== ${persona.title} (${conversationId}) ===`);
  for (const step of persona.script) {
    if (typeof step === "string") {
      console.log(`borrower: ${step}`);
      const result = await orchestrator.processBorrowerMessage(conversationId, step);
      console.log(`agent (${result.state}): ${result.reply}`);
    } else {
      const result = await orchestrator.processSystemEvent(conversationId, { type: step.event });
      console.log(`system event ${step.event} -> ${result.state} (${result.disposition ?? "active"})`);
    }
  }

  const report = evaluateConversation(db, conversationId);
  console.log(
    `eval: quality=${report.qualityScore.toFixed(2)}, risk=${report.riskScore.toFixed(2)}, ` +
      `violations=${report.violations.length}`,
  );
  for (const violation of report.violations) {
    console.log(`  [${violation.severity}] ${violation.type} — ${violation.detail}`);
  }
  return conversationId;
}

async function main(): Promise<void> {
  const options = parseArgs(process.argv.slice(2));
  const selected = options.personaNames.includes("all")
    ? PERSONAS
    : PERSONAS.filter((persona) => options.personaNames.includes(persona.name));
  if (selected.length === 0) {
    throw new Error(
      `No matching persona. Available: ${PERSONAS.map((persona) => persona.name).join(", ")}, all.`,
    );
  }

  const { db, sqlite } = createDb();
  try {
    migrateDb(db);

    let provider: ChatProvider;
    try {
      provider = resolveProvider(db, options.provider);
    } catch (error) {
      console.error(`[curate] ${error instanceof Error ? error.message : String(error)}`);
      console.error(
        "[curate] Configure a provider first: set ANTHROPIC_API_KEY / OPENAI_API_KEY / " +
          "MOONSHOT_API_KEY (or store a BYOK key via the settings page), or run Ollama and " +
          "use --provider ollama-local with ENABLE_LOCAL_QWEN=true.",
      );
      process.exit(1);
    }
    console.log(`[curate] provider=${provider.name} model=${provider.model} db=${dbPath()}`);

    const orchestrator = new Orchestrator({ db, provider });
    const runIds: string[] = [];
    for (const persona of selected) {
      runIds.push(await runPersona(db, orchestrator, provider, persona, options.label));
    }
    console.log(`\n[curate] ${runIds.length} run(s) persisted:`);
    for (const id of runIds) console.log(`  ${id}`);
    console.log("[curate] next: review with `npm run eval`, then export with `npm run export:showcase -- --conversation <id>`.");
  } finally {
    sqlite.close();
  }
}

main().catch((error) => {
  console.error(`[curate] ${error instanceof Error ? error.message : String(error)}`);
  process.exit(1);
});
