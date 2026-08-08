/**
 * CLI: export curated (evaluated) conversations into `showcase-data/`, the
 * committed JSON the read-only showcase UI consumes.
 *
 *   npx tsx scripts/export-showcase.ts --conversation <id> [--conversation <id>]...
 *   npx tsx scripts/export-showcase.ts --all-showcase [--out-dir <dir>]
 *
 * `--conversation` is the human-curation step: only the ids you approve are
 * exported. Existing files for OTHER conversations in the output directory
 * are never deleted.
 */
import path from "node:path";
import { asc, like } from "drizzle-orm";
import { createDb } from "../lib/db/client";
import { migrateDb } from "../lib/db/migrate";
import { conversationTurns } from "../lib/db/schema";
import { exportShowcase } from "../lib/eval/showcase-export";

interface CliOptions {
  conversationIds: string[];
  allShowcase: boolean;
  outDir: string;
}

function parseArgs(argv: string[]): CliOptions {
  const options: CliOptions = {
    conversationIds: [],
    allShowcase: false,
    outDir: path.join(process.cwd(), "showcase-data"),
  };
  for (let index = 0; index < argv.length; index += 1) {
    const arg = argv[index];
    if (arg === "--conversation") {
      const id = argv[++index];
      if (!id) throw new Error("--conversation requires a conversation id.");
      options.conversationIds.push(id);
    } else if (arg === "--all-showcase") {
      options.allShowcase = true;
    } else if (arg === "--out-dir") {
      const dir = argv[++index];
      if (!dir) throw new Error("--out-dir requires a directory path.");
      options.outDir = path.resolve(dir);
    } else {
      throw new Error(`Unknown argument: ${arg}`);
    }
  }
  if (options.conversationIds.length > 0 && options.allShowcase) {
    throw new Error("Use either --conversation or --all-showcase, not both.");
  }
  if (options.conversationIds.length === 0 && !options.allShowcase) {
    throw new Error("Select conversations with --conversation <id> (repeatable) or --all-showcase.");
  }
  return options;
}

function main(): void {
  const options = parseArgs(process.argv.slice(2));
  const { db, sqlite } = createDb();
  try {
    migrateDb(db);
    const ids = options.allShowcase
      ? db
          .selectDistinct({ conversationId: conversationTurns.conversationId })
          .from(conversationTurns)
          .where(like(conversationTurns.conversationId, "showcase-%"))
          .orderBy(asc(conversationTurns.conversationId))
          .all()
          .map((row) => row.conversationId)
      : options.conversationIds;

    if (ids.length === 0) {
      console.log("[export] no matching conversations found; nothing exported.");
      return;
    }

    const result = exportShowcase(db, { conversationIds: ids, outDir: options.outDir });
    for (const id of result.exported) {
      console.log(`[export] wrote conversations/${id}.json`);
    }
    console.log(
      `[export] wrote metrics.json: conversations=${result.metrics.conversationCount}, ` +
        `avg_quality=${result.metrics.avgQuality.toFixed(2)}, ` +
        `avg_risk=${result.metrics.avgRisk.toFixed(2)}, ` +
        `total_violations=${result.metrics.totalViolations}, ` +
        `compliance_pass_rate=${result.metrics.compliancePassRate.toFixed(2)}`,
    );
  } finally {
    sqlite.close();
  }
}

try {
  main();
} catch (error) {
  console.error(`[export] ${error instanceof Error ? error.message : String(error)}`);
  process.exit(1);
}
