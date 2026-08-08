/**
 * POST /api/events — fire a system event into a conversation:
 * timeout | payment_received | zcm_response | zcm_timeout.
 * Agent mode only. System events never call the LLM provider.
 */
import type { SystemEventType } from "@/lib/agent/orchestrator";
import { isAgentMode } from "@/lib/mode";
import { touchConversation } from "@/lib/server/conversations";
import { createEventOrchestrator, getDb } from "@/lib/server/runtime";

const EVENT_TYPES: SystemEventType[] = [
  "timeout",
  "payment_received",
  "zcm_response",
  "zcm_timeout",
];

export async function POST(request: Request) {
  if (!isAgentMode()) {
    return Response.json({ error: "Not found" }, { status: 404 });
  }
  let body: { conversationId?: unknown; event?: unknown };
  try {
    body = await request.json();
  } catch {
    return Response.json({ error: "Invalid JSON body." }, { status: 400 });
  }
  const conversationId = typeof body.conversationId === "string" ? body.conversationId.trim() : "";
  const event = typeof body.event === "string" ? body.event : "";
  if (!conversationId || !EVENT_TYPES.includes(event as SystemEventType)) {
    return Response.json(
      { error: `'conversationId' and an 'event' of ${EVENT_TYPES.join(" | ")} are required.` },
      { status: 400 },
    );
  }
  const db = getDb();
  try {
    const orchestrator = createEventOrchestrator(db);
    const result = await orchestrator.processSystemEvent(conversationId, {
      type: event as SystemEventType,
    });
    touchConversation(db, conversationId);
    return Response.json(result);
  } catch (error) {
    console.error("[api/events] error:", error);
    return Response.json(
      { error: error instanceof Error ? error.message : "System event failed." },
      { status: 500 },
    );
  }
}
