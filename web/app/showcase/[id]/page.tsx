/**
 * /showcase/[id] — one curated conversation rendered as a WhatsApp-style
 * transcript with tool-call annotations and per-turn state chips, plus a
 * metadata sidebar. Read-only; rendered in both app modes.
 */
import { notFound } from "next/navigation";
import { getShowcaseConversation, type ShowcaseTurn } from "@/lib/server/showcase-data";

const SEVERITY_CLASS: Record<string, string> = {
  low: "bg-zinc-100 text-zinc-600",
  medium: "bg-amber-100 text-amber-800",
  high: "bg-orange-100 text-orange-800",
  critical: "bg-rose-100 text-rose-800",
};

function TurnBubble({ turn }: { turn: ShowcaseTurn }) {
  const isBorrower = turn.speaker === "borrower";
  return (
    <div className={`flex ${isBorrower ? "justify-end" : "justify-start"}`}>
      <div
        className={`max-w-[78%] rounded-lg px-3 py-2 text-sm shadow-sm ${
          isBorrower ? "bg-[#d9fdd3] text-zinc-900" : "bg-white text-zinc-900"
        }`}
      >
        <div className="whitespace-pre-wrap">{turn.text}</div>
        {(turn.state || (turn.toolCalls && turn.toolCalls.length > 0)) && (
          <div className="mt-1.5 flex flex-wrap items-center gap-1">
            {turn.state && (
              <span className="rounded-full bg-zinc-100 px-2 py-0.5 text-[10px] font-medium text-zinc-600">
                {turn.state}
              </span>
            )}
            {turn.toolCalls?.map((call, index) => (
              <details
                key={`${call.tool}-${index}`}
                className="rounded border border-zinc-200 bg-zinc-50 px-2 py-0.5 text-[10px]"
              >
                <summary className="cursor-pointer font-medium text-zinc-700">
                  🔧 {call.tool}
                </summary>
                <pre className="mt-1 max-w-md overflow-x-auto p-1 text-[10px] text-zinc-600">
                  {JSON.stringify({ args: call.args, result: call.result }, null, 2)}
                </pre>
              </details>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}

export default async function ShowcaseConversationPage({
  params,
}: {
  params: Promise<{ id: string }>;
}) {
  const { id } = await params;
  const conversation = getShowcaseConversation(id);
  if (!conversation) notFound();

  return (
    <div className="mx-auto flex w-full max-w-6xl gap-6 px-6 py-8">
      <div className="min-w-0 flex-1">
        <h1 className="text-lg font-semibold text-zinc-900">{conversation.title}</h1>
        <p className="mb-4 text-sm text-zinc-500">{conversation.persona}</p>
        <div
          className="space-y-2 rounded-xl border border-zinc-200 bg-[#efeae2] p-4"
          style={{
            backgroundImage:
              "radial-gradient(circle at 1px 1px, rgba(0,0,0,0.04) 1px, transparent 0)",
            backgroundSize: "22px 22px",
          }}
        >
          {conversation.turns.map((turn, index) => (
            <TurnBubble key={index} turn={turn} />
          ))}
        </div>
      </div>

      <aside className="w-72 shrink-0 space-y-4">
        <section className="rounded-lg border border-zinc-200 bg-white p-4 text-sm">
          <h2 className="mb-2 text-xs font-semibold uppercase tracking-wide text-zinc-500">
            Metadata
          </h2>
          <dl className="space-y-1.5">
            <Meta label="Provider">{conversation.provider}</Meta>
            <Meta label="Model">{conversation.model}</Meta>
            <Meta label="Recorded">
              {new Date(conversation.createdAt).toLocaleString()}
            </Meta>
            <Meta label="Turns">{conversation.turns.length}</Meta>
          </dl>
        </section>

        <section className="rounded-lg border border-zinc-200 bg-white p-4 text-sm">
          <h2 className="mb-2 text-xs font-semibold uppercase tracking-wide text-zinc-500">
            Scores
          </h2>
          <dl className="space-y-1.5">
            <Meta label="Quality">{conversation.qualityScore.toFixed(2)}</Meta>
            <Meta label="Risk">{conversation.riskScore.toFixed(2)}</Meta>
            <Meta label="Violations">{conversation.violations.length}</Meta>
          </dl>
        </section>

        <section className="rounded-lg border border-zinc-200 bg-white p-4 text-sm">
          <h2 className="mb-2 text-xs font-semibold uppercase tracking-wide text-zinc-500">
            States traversed
          </h2>
          <div className="flex flex-wrap gap-1">
            {conversation.statesTraversed.map((state) => (
              <span
                key={state}
                className="rounded-full bg-emerald-50 px-2 py-0.5 text-[10px] font-medium text-emerald-700"
              >
                {state}
              </span>
            ))}
          </div>
        </section>

        <section className="rounded-lg border border-zinc-200 bg-white p-4 text-sm">
          <h2 className="mb-2 text-xs font-semibold uppercase tracking-wide text-zinc-500">
            Tools used
          </h2>
          <div className="flex flex-wrap gap-1">
            {conversation.toolsUsed.map((tool) => (
              <span
                key={tool}
                className="rounded-full bg-zinc-100 px-2 py-0.5 text-[10px] font-medium text-zinc-600"
              >
                {tool}
              </span>
            ))}
          </div>
        </section>

        <section className="rounded-lg border border-zinc-200 bg-white p-4 text-sm">
          <h2 className="mb-2 text-xs font-semibold uppercase tracking-wide text-zinc-500">
            Violations
          </h2>
          {conversation.violations.length === 0 && (
            <p className="text-xs text-zinc-400">None — clean run.</p>
          )}
          <ul className="space-y-2">
            {conversation.violations.map((violation, index) => (
              <li key={index} className="rounded-md border border-zinc-100 bg-zinc-50 p-2">
                <span
                  className={`rounded-full px-2 py-0.5 text-[10px] font-medium ${SEVERITY_CLASS[violation.severity] ?? SEVERITY_CLASS.low}`}
                >
                  {violation.severity}
                </span>
                <span className="ml-1.5 text-xs font-medium text-zinc-800">{violation.type}</span>
                <p className="mt-1 text-xs text-zinc-600">{violation.detail}</p>
              </li>
            ))}
          </ul>
        </section>
      </aside>
    </div>
  );
}

function Meta({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div className="flex items-center justify-between gap-2">
      <dt className="text-zinc-500">{label}</dt>
      <dd className="text-right font-medium text-zinc-800">{children}</dd>
    </div>
  );
}
