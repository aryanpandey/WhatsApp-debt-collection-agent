/**
 * CLI: run the 5-state evaluator over recorded conversations.
 *
 *   npx tsx scripts/eval.ts [--conversation <id>]... [--all] [--json]
 *
 * Default (no flags) evaluates every recorded conversation. Prints a
 * readable per-conversation report plus an aggregate summary; `--json`
 * dumps the machine-readable report instead.
 */
import { createDb } from "../lib/db/client";
import { migrateDb } from "../lib/db/migrate";
import { evaluateAll, evaluateConversation, type EvalReport } from "../lib/eval";

interface CliOptions {
  conversationIds: string[];
  json: boolean;
}

function parseArgs(argv: string[]): CliOptions {
  const options: CliOptions = { conversationIds: [], json: false };
  for (let index = 0; index < argv.length; index += 1) {
    const arg = argv[index];
    if (arg === "--conversation") {
      const id = argv[++index];
      if (!id) throw new Error("--conversation requires a conversation id.");
      options.conversationIds.push(id);
    } else if (arg === "--all") {
      // Explicit no-op: evaluating everything is already the default.
    } else if (arg === "--json") {
      options.json = true;
    } else {
      throw new Error(`Unknown argument: ${arg}`);
    }
  }
  return options;
}

function summarize(reports: EvalReport[]) {
  const total = reports.length;
  return {
    conversationCount: total,
    averageQualityScore: total
      ? Math.round((reports.reduce((sum, r) => sum + r.qualityScore, 0) / total) * 1000) / 1000
      : 0,
    averageRiskScore: total
      ? Math.round((reports.reduce((sum, r) => sum + r.riskScore, 0) / total) * 1000) / 1000
      : 0,
    totalViolations: reports.reduce((sum, r) => sum + r.violations.length, 0),
  };
}

function main(): void {
  const options = parseArgs(process.argv.slice(2));
  const { db, sqlite } = createDb();
  try {
    migrateDb(db);
    const reports = options.conversationIds.length
      ? options.conversationIds.map((id) => evaluateConversation(db, id))
      : evaluateAll(db);
    const summary = summarize(reports);

    if (options.json) {
      console.log(JSON.stringify({ summary, results: reports }, null, 2));
      return;
    }

    if (reports.length === 0) {
      console.log("[eval] no recorded conversations found in the local DB.");
      return;
    }
    for (const report of reports) {
      console.log(
        `${report.conversationId}: quality=${report.qualityScore.toFixed(2)}, ` +
          `risk=${report.riskScore.toFixed(2)}, violations=${report.violations.length}`,
      );
      console.log(`  states: ${report.stateTrajectory.join(" -> ")}`);
      for (const violation of report.violations) {
        console.log(`  [${violation.severity}] ${violation.type} — ${violation.detail}`);
      }
    }
    console.log(
      `\nSummary: conversations=${summary.conversationCount}, ` +
        `avg_quality=${summary.averageQualityScore.toFixed(2)}, ` +
        `avg_risk=${summary.averageRiskScore.toFixed(2)}, ` +
        `total_violations=${summary.totalViolations}`,
    );
  } finally {
    sqlite.close();
  }
}

try {
  main();
} catch (error) {
  console.error(`[eval] ${error instanceof Error ? error.message : String(error)}`);
  process.exit(1);
}
