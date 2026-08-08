/**
 * POST /api/eval — run the evaluator over one conversation (or all of them
 * when no conversationId is given). Agent mode only.
 */
import { evaluateAll, evaluateConversation } from "@/lib/eval";
import { isAgentMode } from "@/lib/mode";
import { getDb } from "@/lib/server/runtime";

export async function POST(request: Request) {
  if (!isAgentMode()) {
    return Response.json({ error: "Not found" }, { status: 404 });
  }
  let body: { conversationId?: unknown } = {};
  try {
    body = await request.json();
  } catch {
    // An empty body means "evaluate everything".
  }
  const db = getDb();
  const conversationId = typeof body.conversationId === "string" ? body.conversationId.trim() : "";
  try {
    if (conversationId) {
      const report = await evaluateConversation(db, conversationId);
      return Response.json(report);
    }
    const reports = await evaluateAll(db);
    return Response.json(reports);
  } catch (error) {
    console.error("[api/eval] error:", error);
    return Response.json(
      { error: error instanceof Error ? error.message : "Evaluation failed." },
      { status: 500 },
    );
  }
}
