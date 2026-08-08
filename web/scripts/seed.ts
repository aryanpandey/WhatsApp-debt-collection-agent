/**
 * CLI: migrate + seed the 4 demo borrowers (idempotent upsert) and import
 * the reviewed compliance examples from the legacy Python example DB.
 * Run via `npm run db:seed`.
 */
import { createDb, dbPath } from "../lib/db/client";
import { migrateDb } from "../lib/db/migrate";
import { upsertBorrowerProfile } from "../lib/db/queries";
import { DEMO_BORROWERS } from "../lib/db/seed-data";
import { seedComplianceExamples } from "../lib/eval/seed-compliance-examples";

const { db, sqlite } = createDb();
migrateDb(db);
for (const profile of DEMO_BORROWERS) {
  upsertBorrowerProfile(db, profile);
  console.log(
    `[db:seed] ${profile.conversationId}: POS ${profile.pos}, TOS ${profile.tos}, ` +
      `floor ${profile.settlementFloor}, settlement ${profile.loan.settlementAmount}, ` +
      `${profile.loan.planStructures.length} plan structures`,
  );
}
const examples = seedComplianceExamples(db);
console.log(
  examples.total > 0
    ? `[db:seed] compliance examples: inserted ${examples.inserted}, skipped ${examples.skipped} ` +
        `(${examples.total} in ${examples.sourcePath})`
    : `[db:seed] compliance examples source not found at ${examples.sourcePath}; skipped`,
);
sqlite.close();
console.log(`[db:seed] seeded ${DEMO_BORROWERS.length} borrowers into ${dbPath()}`);
