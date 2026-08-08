/**
 * /metrics — aggregate evaluation dashboard over the curated showcase
 * conversations. Simple Tailwind cards/tables/bars, no chart library.
 * Rendered in both app modes from committed showcase-data/metrics.json.
 */
import Link from "next/link";
import { getShowcaseMetrics } from "@/lib/server/showcase-data";

function StatCard({ label, value, hint }: { label: string; value: string; hint?: string }) {
  return (
    <div className="rounded-xl border border-zinc-200 bg-white p-4 shadow-sm">
      <div className="text-xs font-medium uppercase tracking-wide text-zinc-500">{label}</div>
      <div className="mt-1 text-2xl font-semibold text-zinc-900">{value}</div>
      {hint && <div className="mt-0.5 text-xs text-zinc-400">{hint}</div>}
    </div>
  );
}

function BarRow({ label, count, max }: { label: string; count: number; max: number }) {
  const width = max > 0 ? Math.max(2, Math.round((count / max) * 100)) : 0;
  return (
    <div className="flex items-center gap-3 text-sm">
      <span className="w-44 shrink-0 truncate text-zinc-600" title={label}>
        {label}
      </span>
      <div className="h-3 flex-1 overflow-hidden rounded-full bg-zinc-100">
        <div className="h-full rounded-full bg-emerald-500" style={{ width: `${width}%` }} />
      </div>
      <span className="w-8 shrink-0 text-right font-medium text-zinc-800">{count}</span>
    </div>
  );
}

function BarSection({
  title,
  counts,
  empty,
}: {
  title: string;
  counts: Record<string, number>;
  empty: string;
}) {
  const entries = Object.entries(counts).sort((a, b) => b[1] - a[1]);
  const max = entries[0]?.[1] ?? 0;
  return (
    <section className="rounded-xl border border-zinc-200 bg-white p-5 shadow-sm">
      <h2 className="mb-3 text-sm font-semibold text-zinc-900">{title}</h2>
      {entries.length === 0 && <p className="text-sm text-zinc-400">{empty}</p>}
      <div className="space-y-2">
        {entries.map(([label, count]) => (
          <BarRow key={label} label={label} count={count} max={max} />
        ))}
      </div>
    </section>
  );
}

export default function MetricsPage() {
  const metrics = getShowcaseMetrics();

  if (!metrics) {
    return (
      <div className="mx-auto w-full max-w-5xl px-6 py-8">
        <h1 className="text-xl font-semibold text-zinc-900">Metrics</h1>
        <div className="mt-10 rounded-lg border border-dashed border-zinc-300 bg-white p-10 text-center">
          <p className="text-sm font-medium text-zinc-700">No metrics yet.</p>
          <p className="mt-1 text-sm text-zinc-500">
            Run the local curation pipeline to generate{" "}
            <code className="rounded bg-zinc-100 px-1">showcase-data/metrics.json</code>.
          </p>
        </div>
      </div>
    );
  }

  return (
    <div className="mx-auto w-full max-w-5xl px-6 py-8">
      <div className="flex items-baseline justify-between">
        <h1 className="text-xl font-semibold text-zinc-900">Metrics</h1>
        <span className="text-xs text-zinc-400">
          Generated {new Date(metrics.generatedAt).toLocaleString()}
        </span>
      </div>

      <div className="mt-5 grid grid-cols-2 gap-4 sm:grid-cols-3 lg:grid-cols-6">
        <StatCard label="Conversations" value={String(metrics.conversationCount)} />
        <StatCard label="Avg quality" value={metrics.avgQuality.toFixed(2)} hint="0–1, higher is better" />
        <StatCard label="Avg risk" value={metrics.avgRisk.toFixed(2)} hint="0–1, lower is better" />
        <StatCard label="Violations" value={String(metrics.totalViolations)} />
        <StatCard
          label="Compliance pass"
          value={`${(metrics.compliancePassRate * 100).toFixed(0)}%`}
        />
        <StatCard
          label="Clean runs"
          value={String(metrics.perConversation.filter((c) => c.violationCount === 0).length)}
        />
      </div>

      <div className="mt-6 grid grid-cols-1 gap-4 lg:grid-cols-3">
        <BarSection
          title="Violations by type"
          counts={metrics.violationsByType}
          empty="No violations recorded."
        />
        <BarSection
          title="State transitions"
          counts={metrics.stateTransitionCounts}
          empty="No transitions recorded."
        />
        <BarSection
          title="Tool usage"
          counts={metrics.toolUsageCounts}
          empty="No tool calls recorded."
        />
      </div>

      <section className="mt-6 rounded-xl border border-zinc-200 bg-white p-5 shadow-sm">
        <h2 className="mb-3 text-sm font-semibold text-zinc-900">Per conversation</h2>
        <table className="w-full text-left text-sm">
          <thead>
            <tr className="border-b border-zinc-200 text-xs uppercase tracking-wide text-zinc-500">
              <th className="py-2 pr-4 font-medium">Conversation</th>
              <th className="py-2 pr-4 font-medium">Quality</th>
              <th className="py-2 pr-4 font-medium">Risk</th>
              <th className="py-2 font-medium">Violations</th>
            </tr>
          </thead>
          <tbody>
            {metrics.perConversation.map((conversation) => (
              <tr key={conversation.id} className="border-b border-zinc-100 last:border-0">
                <td className="py-2 pr-4">
                  <Link
                    href={`/showcase/${conversation.id}`}
                    className="font-medium text-emerald-700 hover:underline"
                  >
                    {conversation.title}
                  </Link>
                </td>
                <td className="py-2 pr-4">{conversation.quality.toFixed(2)}</td>
                <td className="py-2 pr-4">{conversation.risk.toFixed(2)}</td>
                <td className="py-2">
                  {conversation.violationCount === 0 ? (
                    <span className="text-emerald-600">0</span>
                  ) : (
                    <span className="text-rose-600">{conversation.violationCount}</span>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>
    </div>
  );
}
