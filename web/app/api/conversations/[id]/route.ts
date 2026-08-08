/**
 * GET /api/conversations/[id] — full history + current state (ladder
 * position, micro-state snapshot, disposition). Agent mode only.
 */
import { isAgentMode } from "@/lib/mode";
import { getConversationDetail } from "@/lib/server/conversations";
import { getDb } from "@/lib/server/runtime";

export async function GET(_request: Request, context: { params: Promise<{ id: string }> }) {
  if (!isAgentMode()) {
    return Response.json({ error: "Not found" }, { status: 404 });
  }
  const { id } = await context.params;
  const detail = getConversationDetail(getDb(), decodeURIComponent(id));
  if (!detail) {
    return Response.json({ error: `Conversation '${id}' not found.` }, { status: 404 });
  }
  return Response.json(detail);
}
