# Debt Collection Agent — 5-State Revamp (Next.js)

A WhatsApp-style debt-collection conversational agent, rebuilt as a **5-state, tool-using state machine** in TypeScript/Next.js. This is the revamp of the legacy Python system in the repo root (which remains untouched as the legacy local runtime/eval harness).

## Two run modes

One codebase, gated by `APP_MODE`:

| Mode | Where | What runs |
|---|---|---|
| `agent` (default) | local | Full agent: chat UI, BYOK providers, local Qwen via Ollama, eval harness, local SQLite persistence |
| `showcase` | Vercel | Read-only: curated conversations (`/showcase`) + metrics dashboard (`/metrics`) rendered from committed JSON in `showcase-data/`. Chat/keys/eval/conversations/events routes return 404. No secrets, no database. |

## Architecture

```
app/            Next.js App Router — chat UI, settings (BYOK), showcase + metrics pages, API routes
lib/agent/
  states/       5 state definitions: behaviour / behavioural variance (recursive ladders) /
                messaging style / per-state tool allowlist — the heart of the design
  state-machine.ts   5-state transition matrix, entry routing, dormant wake-up, exit hints
  orchestrator.ts    per-turn loop: compliance pre-check → micro-state/classify → entry routing →
                     exit-hint detection → ladder routing → tool calls (allowlist-filtered) →
                     style-constrained generation → draft compliance → persistence
  tools/        7 tools, registry + per-state allowlist enforcement
  providers/    anthropic / openai / moonshot / ollama-local behind one ChatProvider interface
  micro-state.ts     6-dimension belief state (atp, wtp, trust, cooperation, urgency, phase),
                     temporal smoothing, intent classification, first-turn entry decision
  compliance/   deterministic rules → embedding similarity → LLM judge (same precedence as the
                legacy Python engine)
  timing.ts     quiet hours 19:00–08:00 IST, 4h follow-up spacing, 7-day dormancy
  amounts.ts    floor ≤ POS ≤ TOS invariants, quoted-amount consistency, future-date validation
lib/eval/       deterministic evaluator: classifications, 5-state transition legality,
                tool/allowlist consistency, credit-score gate, timing, compliance, amounts →
                quality/risk scores (1:1 port of the legacy eval_takehome.py scoring)
lib/db/         Drizzle + better-sqlite3 (local file: data/agent.sqlite3)
showcase-data/  committed curated transcripts + metrics.json (what showcase mode renders)
scripts/        migrate, seed, eval, curate-showcase, export-showcase
```

## The 5 states

Entry is unrouted: on the first borrower message an LLM call picks `intent_discovery` or `hardship_understanding`.

1. **intent_discovery** — establish purpose, classify intent (unclear / wants_settlement / wants_closure / refuses / disputes / hardship / asks_time), route onward. Probe ladder: acknowledge → probe → categorize → route; unclear gets max 2 rephrases then a menu.
2. **hardship_understanding** — empathy-first severity assessment (nature → duration → capacity). Routes to negotiation (adjusted posture), dormant (temporary no-capacity), or escalation (severe). No settlement/payment tools in this state.
3. **negotiation** — options come from the loan record (the borrower never proposes a number). Ladder: full POS → settlement offer (**credit-score disclosure gate**: settlement cannot proceed until the borrower is told it can affect their credit score — enforced deterministically in `record_payment_commitment`) → structured plans → final-best → resolution. Max 2 loops per rung.
4. **commitment** — lock amount + date, recap, instructions, record; reminder ladder with one renegotiation re-entry.
5. **resolution** — dispositions: `paid_closed` / `escalated` (reason-coded) / `dormant` (wake-up re-enters progression states with full context).

Global exit hints (legal threat, DNC, abuse, "already paid", severe hardship, final refusal) break any ladder from any state. Each state sees only its own tool allowlist.

## Tools

`get_customer_details` (loan + settlement details), `get_acceptable_due_date`, `get_borrower_profile`, `calculate_settlement_options`, `record_payment_commitment`, `escalate_to_human`, `schedule_follow_up`.

## Local setup (agent mode)

```bash
npm install
cp .env.example .env        # fill in at least one provider key
npm run db:migrate
npm run db:seed             # 4 demo borrowers + 48 compliance examples
npm run dev                 # http://localhost:3000
```

### Inference: BYOK (local only)

Keys come from the **Settings** page (stored AES-GCM-encrypted in the local SQLite DB) or env vars: `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `MOONSHOT_API_KEY`.

**Subscriptions don't work here.** Claude Pro/Max and ChatGPT Plus/Pro do not include API access — API keys are separate pay-per-token products from the providers' developer consoles (console.anthropic.com / platform.openai.com / platform.moonshot.ai). Anthropic additionally bans third-party use of subscription OAuth tokens, and OpenAI's Codex OAuth reuse is ToS-gray. Use real API keys.

### Local Qwen 9B (curation only)

```bash
# needs Ollama running locally with the model pulled
ENABLE_LOCAL_QWEN=true npm run dev
```

`OLLAMA_BASE_URL` / `OLLAMA_MODEL` (default `qwen2.5:9b`) can override the connection. The router hard-refuses the local provider unless the flag is set, and no provider exists in showcase mode.

**Why not Qwen on Vercel?** A quantized 9B is ~5–6 GB; Vercel serverless functions cap at ~250 MB unzipped, have no GPU, and time-bound execution. If a self-hosted model is ever needed behind a live deployment, run it on an external GPU host (Modal / RunPod / Together / Fireworks) behind the same `ChatProvider` interface.

## Curation workflow (produce the deployed content)

```bash
# 1. run scripted personas through the real orchestrator (needs a provider)
npm run curate -- --persona all --provider anthropic

# 2. score the runs
npm run eval -- --all --json

# 3. review conversations + scores, then export the approved ones
npm run export:showcase -- --conversation showcase-cooperative-payer-<label> --conversation showcase-hardship-case-<label>

# 4. commit showcase-data/ — the deployed app renders exactly this
```

Personas: cooperative-payer, hardship-case, negotiator, refuser, escalation-case, multilingual.

## Deploying the showcase (Vercel)

- Import the repo, set **project root to `web/`**.
- `APP_MODE=showcase` (already in `vercel.json`); no other env vars needed.
- The site renders `/showcase` + `/metrics` from committed `showcase-data/`; all agent routes 404.

## Testing

```bash
npx vitest run        # 173 tests: contracts, states, tools, providers, micro-state,
                      # compliance, orchestrator, evaluator, showcase export
npm run build         # type-checks + builds; verify both APP_MODE=agent and APP_MODE=showcase
```

## Relationship to the legacy Python codebase

Kept and ported: timing rules, amount rules, compliance rule layer + judge + embeddings, micro-state belief math, eval scoring/check chain, persistence entities, demo borrowers, compliance examples.

Dropped deliberately: identity/Aadhaar verification (no verification state), the BiLSTM classifier (the LLM inference call doubles as classifier), cloud Ollama integration, `fused_model/` LoRA track, `src/learning` RL scaffolding, hosted database (local SQLite + committed JSON instead).
