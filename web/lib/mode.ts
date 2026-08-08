/**
 * APP_MODE gating helper.
 *
 * Two run modes from one codebase:
 * - `agent` (default, local): full chat UI, agent API routes, BYOK, local Qwen.
 * - `showcase` (Vercel): read-only curated showcase + metrics pages only.
 */

export type AppMode = "agent" | "showcase";

export function getAppMode(): AppMode {
  return process.env.APP_MODE === "showcase" ? "showcase" : "agent";
}

export function isAgentMode(): boolean {
  return getAppMode() === "agent";
}

export function isShowcaseMode(): boolean {
  return getAppMode() === "showcase";
}

export function isLocalQwenEnabled(): boolean {
  return process.env.ENABLE_LOCAL_QWEN === "true";
}
