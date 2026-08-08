/**
 * /showcase — gallery of curated conversations. Rendered in BOTH app modes
 * (in showcase mode this is the deployment's main surface). Reads committed
 * JSON from showcase-data/ at request/build time — no DB, no inference.
 */
import Link from "next/link";
import { listShowcaseConversations } from "@/lib/server/showcase-data";

const STATE_CHIP = "rounded-full bg-emerald-50 px-2 py-0.5 text-[10px] font-medium text-emerald-700";

function scoreClass(score: number, invert = false): string {
  const good = invert ? score <= 0.3 : score >= 0.7;
  const mid = invert ? score <= 0.6 : score >= 0.4;
  if (good) return "text-emerald-600";
  if (mid) return "text-amber-600";
  return "text-rose-600";
}

export default function ShowcasePage() {
  const conversations = listShowcaseConversations();

  return (
    <div className="mx-auto w-full max-w-5xl px-6 py-8">
      <h1 className="text-xl font-semibold text-zinc-900">Showcase</h1>
      <p className="mt-1 text-sm text-zinc-500">
        Curated conversations with the 5-state debt-collection agent — recorded locally,
        evaluated, and exported read-only.
      </p>

      {conversations.length === 0 && (
        <div className="mt-10 rounded-lg border border-dashed border-zinc-300 bg-white p-10 text-center">
          <p className="text-sm font-medium text-zinc-700">No curated conversations yet.</p>
          <p className="mt-1 text-sm text-zinc-500">
            Run the local curation pipeline (curate → evaluate → export) to publish
            transcripts into <code className="rounded bg-zinc-100 px-1">showcase-data/</code>.
          </p>
        </div>
      )}

      <div className="mt-6 grid grid-cols-1 gap-4 sm:grid-cols-2">
        {conversations.map((conversation) => (
          <Link
            key={conversation.id}
            href={`/showcase/${conversation.id}`}
            className="block rounded-xl border border-zinc-200 bg-white p-5 shadow-sm transition hover:border-emerald-300 hover:shadow"
          >
            <div className="flex items-start justify-between gap-3">
              <div>
                <h2 className="text-sm font-semibold text-zinc-900">{conversation.title}</h2>
                <p className="mt-0.5 text-xs text-zinc-500">{conversation.persona}</p>
              </div>
              <div className="shrink-0 text-right text-xs">
                <div>
                  quality{" "}
                  <span className={`font-semibold ${scoreClass(conversation.qualityScore)}`}>
                    {conversation.qualityScore.toFixed(2)}
                  </span>
                </div>
                <div>
                  risk{" "}
                  <span className={`font-semibold ${scoreClass(conversation.riskScore, true)}`}>
                    {conversation.riskScore.toFixed(2)}
                  </span>
                </div>
              </div>
            </div>
            <div className="mt-3 flex flex-wrap gap-1">
              {conversation.statesTraversed.map((state) => (
                <span key={state} className={STATE_CHIP}>
                  {state}
                </span>
              ))}
            </div>
            <div className="mt-3 flex items-center justify-between text-[11px] text-zinc-400">
              <span>
                {conversation.turns.length} turns · {conversation.violations.length} violation
                {conversation.violations.length === 1 ? "" : "s"}
              </span>
              <span>
                {conversation.provider}/{conversation.model}
              </span>
            </div>
          </Link>
        ))}
      </div>
    </div>
  );
}
