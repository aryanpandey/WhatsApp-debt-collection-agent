/**
 * Database client factory (server-only — never import from client components).
 *
 * Uses better-sqlite3 against a local file (default `web/data/agent.sqlite3`,
 * overridable via AGENT_DB_PATH). Tests pass ":memory:".
 */
import fs from "node:fs";
import path from "node:path";
import Database from "better-sqlite3";
import { drizzle } from "drizzle-orm/better-sqlite3";
import * as schema from "./schema";

export const DEFAULT_DB_PATH = path.join(process.cwd(), "data", "agent.sqlite3");

export function dbPath(): string {
  return process.env.AGENT_DB_PATH ?? DEFAULT_DB_PATH;
}

export function createSqlite(pathOrMemory: string = dbPath()): Database.Database {
  if (pathOrMemory !== ":memory:") {
    fs.mkdirSync(path.dirname(pathOrMemory), { recursive: true });
  }
  const sqlite = new Database(pathOrMemory);
  sqlite.pragma("journal_mode = WAL");
  sqlite.pragma("foreign_keys = ON");
  return sqlite;
}

export function createDb(pathOrMemory: string = dbPath()) {
  const sqlite = createSqlite(pathOrMemory);
  const db = drizzle(sqlite, { schema });
  return { db, sqlite };
}

export type Db = ReturnType<typeof createDb>["db"];
export type Sqlite = ReturnType<typeof createDb>["sqlite"];
