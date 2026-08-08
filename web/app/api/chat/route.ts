/**
 * POST /api/chat — run one borrower message through the orchestrator.
 * Agent mode only; 404 in showcase mode (the deployment never infers).
 */
import { ProviderError } from "@/lib/agent/providers/types";
import { isAgentMode } from "@/lib/mode";
import { touchConversation } from "@/lib/server/conversations";
import { createOrchestrator, getDb } from "@/lib/server/runtime";

export async function POST(request: Request) {
  if (!isAgentMode()) {
    return Response.json({ error: "Not found" }, { status: 404 });
  }
  let body: { conversationId?: unknown; message?: unknown };
  try {
    body = await request.json();
  } catch {
    return Response.json({ error: "Invalid JSON body." }, { status: 400 });
  }
  const conversationId = typeof body.conversationId === "string" ? body.conversationId.trim() : "";
  const message = typeof body.message === "string" ? body.message.trim() : "";
  if (!conversationId || !message) {
    return Response.json(
      { error: "Both 'conversationId' and 'message' are required." },
      { status: 400 },
    );
  }

  const db = getDb();
  try {
    const orchestrator = createOrchestrator(db);
    const result = await orchestrator.processBorrowerMessage(conversationId, message);
    touchConversation(db, conversationId);
    return Response.json(result);
  } catch (error) {
    if (error instanceof ProviderError) {
      return Response.json({ error: error.message }, { status: 400 });
    }
    console.error("[api/chat] orchestrator error:", error);
    return Response.json(
      { error: error instanceof Error ? error.message : "Agent turn failed." },
      { status: 500 },
    );
  }
}
