/**
 * /api/conversations — GET lists conversations (+ demo borrowers for the
 * "new conversation" picker); POST creates a chat for a demo borrower.
 * Agent mode only; 404 in showcase mode.
 */
import { isAgentMode } from "@/lib/mode";
import {
  createConversationForBorrower,
  demoBorrowerOptions,
  listConversations,
} from "@/lib/server/conversations";
import { getDb } from "@/lib/server/runtime";

export function GET() {
  if (!isAgentMode()) {
    return Response.json({ error: "Not found" }, { status: 404 });
  }
  const db = getDb();
  return Response.json({
    conversations: listConversations(db),
    borrowers: demoBorrowerOptions(),
  });
}

export async function POST(request: Request) {
  if (!isAgentMode()) {
    return Response.json({ error: "Not found" }, { status: 404 });
  }
  let body: { borrowerProfileId?: unknown };
  try {
    body = await request.json();
  } catch {
    return Response.json({ error: "Invalid JSON body." }, { status: 400 });
  }
  const profileId =
    typeof body.borrowerProfileId === "string" ? body.borrowerProfileId.trim() : "";
  if (!profileId) {
    return Response.json({ error: "'borrowerProfileId' is required." }, { status: 400 });
  }
  const created = createConversationForBorrower(getDb(), profileId);
  if (!created) {
    return Response.json(
      { error: `Unknown demo borrower profile '${profileId}'.` },
      { status: 404 },
    );
  }
  return Response.json(created, { status: 201 });
}
