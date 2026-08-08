/**
 * Seeds the `compliance_examples` table from the legacy Python vector-store
 * DB (`data/eval_compliance_examples.sqlite3`, 48 reviewed examples across
 * the dnc / legal / abuse / hardship categories).
 *
 * Column mapping (Python → Drizzle `complianceExamples`):
 *   category       → category        (verbatim: dnc | legal | abuse | hardship)
 *   text           → text            (verbatim)
 *   embedding_json → embedding_json  (preserved when present; usually null
 *                                    because the Python seed wrote no vectors)
 *   created_at     → created_at      (verbatim)
 *
 * Idempotent: existing (category, text) pairs are skipped. Readable
 * directly with better-sqlite3 — no Python dependency.
 */
import fs from "node:fs";
import path from "node:path";
import Database from "better-sqlite3";
import type { Db } from "../db/client";
import { complianceExamples } from "../db/schema";

/** Default location of the legacy Python example DB, relative to `web/`. */
export function defaultComplianceExamplesPath(): string {
  return (
    process.env.COMPLIANCE_EXAMPLES_DB ??
    path.join(process.cwd(), "..", "data", "eval_compliance_examples.sqlite3")
  );
}

interface SourceRow {
  category: string;
  text: string;
  embedding_json: string | null;
  created_at: string | null;
}

export interface SeedComplianceExamplesResult {
  sourcePath: string;
  inserted: number;
  skipped: number;
  total: number;
}

/**
 * Import the reviewed compliance examples into the given DB.
 * Returns zero counts (with the source path) when the source DB is absent.
 */
export function seedComplianceExamples(
  db: Db,
  options: { sourcePath?: string } = {},
): SeedComplianceExamplesResult {
  const sourcePath = options.sourcePath ?? defaultComplianceExamplesPath();
  if (!fs.existsSync(sourcePath)) {
    return { sourcePath, inserted: 0, skipped: 0, total: 0 };
  }

  const source = new Database(sourcePath, { readonly: true });
  let rows: SourceRow[];
  try {
    rows = source
      .prepare("SELECT category, text, embedding_json, created_at FROM compliance_examples")
      .all() as SourceRow[];
  } finally {
    source.close();
  }

  const existing = new Set(
    db
      .select({ category: complianceExamples.category, text: complianceExamples.text })
      .from(complianceExamples)
      .all()
      .map((row) => `${row.category}${row.text}`),
  );

  let inserted = 0;
  let skipped = 0;
  for (const row of rows) {
    if (existing.has(`${row.category}${row.text}`)) {
      skipped += 1;
      continue;
    }
    db.insert(complianceExamples)
      .values({
        category: row.category,
        text: row.text,
        embeddingJson: row.embedding_json,
        createdAt: row.created_at ?? new Date().toISOString(),
      })
      .run();
    inserted += 1;
  }

  return { sourcePath, inserted, skipped, total: rows.length };
}
