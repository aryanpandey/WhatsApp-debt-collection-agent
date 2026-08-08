/**
 * CLI: apply Drizzle migrations to the local agent database.
 * Run via `npm run db:migrate`.
 */
import { createDb, dbPath } from "../lib/db/client";
import { migrateDb } from "../lib/db/migrate";

const { db, sqlite } = createDb();
migrateDb(db);
sqlite.close();
console.log(`[db:migrate] applied migrations to ${dbPath()}`);
