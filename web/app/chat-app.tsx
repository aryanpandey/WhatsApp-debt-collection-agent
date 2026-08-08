"use client";

/**
 * Agent-mode chat UI — a Next.js port of the Python local-runtime UI
 * (`src/local_runtime/ui/index.html` + `app.js`).
 *
 * Three panes: conversation list + new-conversation picker (left), a
 * WhatsApp-style chat thread with message input (center), and a state panel
 * with ladder/micro-state snapshot, last-turn tool calls, and system-event
 * buttons (right). All data flows through the /api/* route handlers — no
 * server-only imports here.
 */
import { useCallback, useEffect, useRef, useState } from "react";
import type {
  ConversationStateRecord,
  ToolCallRecord,
} from "@/lib/agent/types";

// ---------------------------------------------------------------------------
// API response shapes (mirror lib/server/conversations.ts + orchestrator)
// ---------------------------------------------------------------------------

interface ConversationSummary {
  conversationId: string;
  fullName: string;
  currentState: string;
  disposition: string | null;
  turnCount: number;
  lastMessage: string | null;
  lastMessageRole: "agent" | "borrower" | "system" | null;
  lastActivity: string;
}

interface DemoBorrowerOption {
  profileId: string;
  fullName: string;
  preferredLanguage: string;
  dpd: number;
  pos: number;
  metadata: Record<string, unknown>;
}

interface ConversationTurnView {
  turnIndex: number;
  timestamp: string;
  inboundType: string;
  inboundText: string | null;
  eventType: string | null;
  stateBefore: string;
  stateAfter: string;
  outboundMessage: string | null;
  toolCalls: ToolCallRecord[];
}

interface ConversationDetail {
  conversationId: string;
  fullName: string | null;
  status: string;
  state: ConversationStateRecord | null;
  turns: ConversationTurnView[];
}

interface BorrowerTurnResult {
  reply: string;
  state: string;
  disposition: string | null;
  toolCalls: ToolCallRecord[];
  traceId: string;
}

const SYSTEM_EVENTS = [
  { type: "timeout", label: "Timeout" },
  { type: "payment_received", label: "Payment received" },
  { type: "zcm_response", label: "ZCM response" },
  { type: "zcm_timeout", label: "ZCM timeout" },
] as const;

const STATE_COLORS: Record<string, string> = {
  unrouted: "bg-zinc-200 text-zinc-700",
  intent_discovery: "bg-sky-100 text-sky-800",
  hardship_understanding: "bg-violet-100 text-violet-800",
  negotiation: "bg-amber-100 text-amber-800",
  commitment: "bg-emerald-100 text-emerald-800",
  resolution: "bg-rose-100 text-rose-800",
};

function stateChipClass(state: string): string {
  return STATE_COLORS[state] ?? "bg-zinc-200 text-zinc-700";
}

function formatTime(iso: string): string {
  const date = new Date(iso);
  return Number.isNaN(date.getTime()) ? iso : date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}

async function readError(response: Response): Promise<string> {
  try {
    const payload = (await response.json()) as { error?: string };
    return payload.error ?? `Request failed (HTTP ${response.status}).`;
  } catch {
    return `Request failed (HTTP ${response.status}).`;
  }
}

// ---------------------------------------------------------------------------
// Main component
// ---------------------------------------------------------------------------

export default function ChatApp() {
  const [conversations, setConversations] = useState<ConversationSummary[]>([]);
  const [borrowers, setBorrowers] = useState<DemoBorrowerOption[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [detail, setDetail] = useState<ConversationDetail | null>(null);
  const [lastTurn, setLastTurn] = useState<BorrowerTurnResult | null>(null);
  const [pickerOpen, setPickerOpen] = useState(false);
  const [sending, setSending] = useState(false);
  const [busyEvent, setBusyEvent] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const threadRef = useRef<HTMLDivElement>(null);

  const loadList = useCallback(async () => {
    const response = await fetch("/api/conversations");
    if (!response.ok) throw new Error(await readError(response));
    const payload = (await response.json()) as {
      conversations: ConversationSummary[];
      borrowers: DemoBorrowerOption[];
    };
    setConversations(payload.conversations);
    setBorrowers(payload.borrowers);
    return payload.conversations;
  }, []);

  const loadDetail = useCallback(async (conversationId: string) => {
    const response = await fetch(`/api/conversations/${encodeURIComponent(conversationId)}`);
    if (!response.ok) throw new Error(await readError(response));
    setDetail((await response.json()) as ConversationDetail);
  }, []);

  useEffect(() => {
    loadList()
      .then((list) => {
        if (list.length > 0) {
          setSelectedId((current) => current ?? list[0].conversationId);
        }
      })
      .catch((err: Error) => setError(err.message));
  }, [loadList]);

  useEffect(() => {
    if (selectedId) {
      loadDetail(selectedId).catch((err: Error) => setError(err.message));
    }
  }, [selectedId, loadDetail]);

  useEffect(() => {
    const thread = threadRef.current;
    if (thread) thread.scrollTop = thread.scrollHeight;
  }, [detail, sending]);

  async function createConversation(profileId: string) {
    setError(null);
    setPickerOpen(false);
    try {
      const response = await fetch("/api/conversations", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ borrowerProfileId: profileId }),
      });
      if (!response.ok) throw new Error(await readError(response));
      const created = (await response.json()) as ConversationSummary;
      await loadList();
      setLastTurn(null);
      setSelectedId(created.conversationId);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  }

  async function sendMessage(message: string) {
    if (!selectedId || !message.trim()) return;
    setSending(true);
    setError(null);
    try {
      const response = await fetch("/api/chat", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ conversationId: selectedId, message: message.trim() }),
      });
      if (!response.ok) throw new Error(await readError(response));
      setLastTurn((await response.json()) as BorrowerTurnResult);
      await Promise.all([loadDetail(selectedId), loadList()]);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setSending(false);
    }
  }

  async function fireEvent(eventType: string) {
    if (!selectedId) return;
    setBusyEvent(eventType);
    setError(null);
    try {
      const response = await fetch("/api/events", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ conversationId: selectedId, event: eventType }),
      });
      if (!response.ok) throw new Error(await readError(response));
      setLastTurn(null);
      await Promise.all([loadDetail(selectedId), loadList()]);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyEvent(null);
    }
  }

  return (
    <div className="flex h-[calc(100vh-3.5rem)] min-h-0 bg-[#efeae2]">
      <Sidebar
        conversations={conversations}
        selectedId={selectedId}
        onSelect={(id) => {
          setLastTurn(null);
          setSelectedId(id);
        }}
        onNewChat={() => setPickerOpen(true)}
      />

      <div className="flex min-w-0 flex-1 flex-col">
        <ChatHeader detail={detail} />
        {error && (
          <div className="border-b border-rose-200 bg-rose-50 px-4 py-2 text-sm text-rose-700">
            {error}
          </div>
        )}
        <div
          ref={threadRef}
          className="flex-1 space-y-2 overflow-y-auto px-6 py-4"
          style={{
            backgroundImage:
              "radial-gradient(circle at 1px 1px, rgba(0,0,0,0.04) 1px, transparent 0)",
            backgroundSize: "22px 22px",
          }}
        >
          {!selectedId && (
            <EmptyHint text="Create a conversation from a demo borrower to start chatting." />
          )}
          {selectedId && detail && detail.turns.length === 0 && !sending && (
            <EmptyHint text="No messages yet — send the first borrower message below." />
          )}
          {detail?.turns.map((turn) => (
            <TurnView key={turn.turnIndex} turn={turn} />
          ))}
          {sending && <TypingIndicator />}
        </div>
        <MessageInput
          disabled={!selectedId || sending}
          onSend={sendMessage}
        />
      </div>

      <StatePanel
        detail={detail}
        lastTurn={lastTurn}
        busyEvent={busyEvent}
        onFireEvent={fireEvent}
      />

      {pickerOpen && (
        <BorrowerPicker
          borrowers={borrowers}
          onPick={createConversation}
          onClose={() => setPickerOpen(false)}
        />
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Sidebar
// ---------------------------------------------------------------------------

function Sidebar({
  conversations,
  selectedId,
  onSelect,
  onNewChat,
}: {
  conversations: ConversationSummary[];
  selectedId: string | null;
  onSelect: (id: string) => void;
  onNewChat: () => void;
}) {
  return (
    <aside className="flex w-72 shrink-0 flex-col border-r border-zinc-200 bg-white">
      <div className="flex items-center justify-between border-b border-zinc-200 px-4 py-3">
        <h2 className="text-sm font-semibold text-zinc-800">Conversations</h2>
        <button
          onClick={onNewChat}
          className="rounded-md bg-emerald-600 px-2.5 py-1 text-xs font-medium text-white hover:bg-emerald-700"
        >
          + New
        </button>
      </div>
      <div className="flex-1 overflow-y-auto">
        {conversations.length === 0 && (
          <p className="px-4 py-6 text-sm text-zinc-500">
            No conversations yet. Start one from a demo borrower.
          </p>
        )}
        {conversations.map((conversation) => (
          <button
            key={conversation.conversationId}
            onClick={() => onSelect(conversation.conversationId)}
            className={`block w-full border-b border-zinc-100 px-4 py-3 text-left hover:bg-zinc-50 ${
              conversation.conversationId === selectedId ? "bg-emerald-50" : ""
            }`}
          >
            <div className="flex items-center justify-between gap-2">
              <span className="truncate text-sm font-medium text-zinc-900">
                {conversation.fullName}
              </span>
              <span
                className={`shrink-0 rounded-full px-2 py-0.5 text-[10px] font-medium ${stateChipClass(conversation.currentState)}`}
              >
                {conversation.currentState}
              </span>
            </div>
            <div className="mt-0.5 truncate text-xs text-zinc-500">
              {conversation.lastMessage
                ? `${conversation.lastMessageRole === "agent" ? "Agent: " : conversation.lastMessageRole === "borrower" ? "Borrower: " : ""}${conversation.lastMessage}`
                : "No messages yet"}
            </div>
            <div className="mt-0.5 text-[10px] text-zinc-400">
              {conversation.turnCount} turn{conversation.turnCount === 1 ? "" : "s"}
              {conversation.disposition ? ` · ${conversation.disposition}` : ""}
            </div>
          </button>
        ))}
      </div>
    </aside>
  );
}

// ---------------------------------------------------------------------------
// Chat thread
// ---------------------------------------------------------------------------

function ChatHeader({ detail }: { detail: ConversationDetail | null }) {
  return (
    <div className="flex items-center justify-between border-b border-zinc-200 bg-white px-6 py-3">
      <div>
        <div className="text-sm font-semibold text-zinc-900">
          {detail?.fullName ?? "Select a conversation"}
        </div>
        {detail && (
          <div className="text-xs text-zinc-500">{detail.conversationId}</div>
        )}
      </div>
      {detail?.state && (
        <div className="flex items-center gap-2">
          {detail.state.disposition && (
            <span className="rounded-full bg-rose-100 px-2.5 py-0.5 text-xs font-medium text-rose-800">
              {detail.state.disposition}
            </span>
          )}
          <span
            className={`rounded-full px-2.5 py-0.5 text-xs font-medium ${stateChipClass(detail.state.currentState)}`}
          >
            {detail.state.currentState}
          </span>
        </div>
      )}
    </div>
  );
}

function TurnView({ turn }: { turn: ConversationTurnView }) {
  return (
    <>
      {turn.inboundText && (
        <Bubble speaker="borrower" text={turn.inboundText} time={turn.timestamp} />
      )}
      {turn.eventType && (
        <div className="flex justify-center">
          <span className="rounded-full bg-amber-100 px-3 py-1 text-xs text-amber-800">
            System event: {turn.eventType} · {formatTime(turn.timestamp)}
          </span>
        </div>
      )}
      {turn.outboundMessage && (
        <Bubble
          speaker="agent"
          text={turn.outboundMessage}
          time={turn.timestamp}
          state={turn.stateAfter}
        />
      )}
    </>
  );
}

function Bubble({
  speaker,
  text,
  time,
  state,
}: {
  speaker: "agent" | "borrower";
  text: string;
  time: string;
  state?: string;
}) {
  const isBorrower = speaker === "borrower";
  return (
    <div className={`flex ${isBorrower ? "justify-end" : "justify-start"}`}>
      <div
        className={`max-w-[75%] rounded-lg px-3 py-2 text-sm shadow-sm ${
          isBorrower ? "bg-[#d9fdd3] text-zinc-900" : "bg-white text-zinc-900"
        }`}
      >
        <div className="whitespace-pre-wrap">{text}</div>
        <div className="mt-1 flex items-center justify-end gap-2 text-[10px] text-zinc-500">
          {state && (
            <span className={`rounded-full px-1.5 py-px ${stateChipClass(state)}`}>{state}</span>
          )}
          <span>{formatTime(time)}</span>
        </div>
      </div>
    </div>
  );
}

function TypingIndicator() {
  return (
    <div className="flex justify-start">
      <div className="rounded-lg bg-white px-3 py-2 text-sm text-zinc-400 shadow-sm">
        Agent is typing…
      </div>
    </div>
  );
}

function EmptyHint({ text }: { text: string }) {
  return (
    <div className="flex justify-center pt-10">
      <span className="rounded-lg bg-white/80 px-4 py-2 text-sm text-zinc-500 shadow-sm">
        {text}
      </span>
    </div>
  );
}

function MessageInput({
  disabled,
  onSend,
}: {
  disabled: boolean;
  onSend: (message: string) => void;
}) {
  const [value, setValue] = useState("");
  return (
    <form
      className="flex items-center gap-2 border-t border-zinc-200 bg-white px-4 py-3"
      onSubmit={(event) => {
        event.preventDefault();
        if (!value.trim()) return;
        onSend(value);
        setValue("");
      }}
    >
      <input
        value={value}
        onChange={(event) => setValue(event.target.value)}
        disabled={disabled}
        maxLength={2000}
        placeholder={disabled ? "Select or create a conversation…" : "Type a borrower message…"}
        className="flex-1 rounded-full border border-zinc-300 bg-white px-4 py-2 text-sm outline-none focus:border-emerald-500 disabled:bg-zinc-100"
      />
      <button
        type="submit"
        disabled={disabled || !value.trim()}
        className="rounded-full bg-emerald-600 px-4 py-2 text-sm font-medium text-white hover:bg-emerald-700 disabled:bg-zinc-300"
      >
        Send
      </button>
    </form>
  );
}

// ---------------------------------------------------------------------------
// Right-hand state panel
// ---------------------------------------------------------------------------

function StatePanel({
  detail,
  lastTurn,
  busyEvent,
  onFireEvent,
}: {
  detail: ConversationDetail | null;
  lastTurn: BorrowerTurnResult | null;
  busyEvent: string | null;
  onFireEvent: (eventType: string) => void;
}) {
  const state = detail?.state ?? null;
  return (
    <aside className="flex w-80 shrink-0 flex-col gap-4 overflow-y-auto border-l border-zinc-200 bg-zinc-50 p-4">
      <section className="rounded-lg border border-zinc-200 bg-white p-3">
        <h3 className="mb-2 text-xs font-semibold uppercase tracking-wide text-zinc-500">
          Conversation state
        </h3>
        {!state && <p className="text-sm text-zinc-400">No conversation selected.</p>}
        {state && (
          <dl className="space-y-1.5 text-sm">
            <Row label="State">
              <span className={`rounded-full px-2 py-0.5 text-xs font-medium ${stateChipClass(state.currentState)}`}>
                {state.currentState}
              </span>
            </Row>
            <Row label="Disposition">
              {state.disposition ?? "—"}
              {state.escalationReason ? ` (${state.escalationReason})` : ""}
            </Row>
            <Row label="Ladder">
              {state.ladder
                ? `${state.ladder.ladderKey} · rung ${state.ladder.rung} · loop ${state.ladder.loopsAtRung + 1}`
                : "—"}
            </Row>
            <Row label="Credit-score gate">
              {state.creditScoreDisclosed ? "disclosed" : "pending"}
            </Row>
          </dl>
        )}
      </section>

      <section className="rounded-lg border border-zinc-200 bg-white p-3">
        <h3 className="mb-2 text-xs font-semibold uppercase tracking-wide text-zinc-500">
          Micro-state snapshot
        </h3>
        {!state?.microState && <p className="text-sm text-zinc-400">No belief state yet.</p>}
        {state?.microState && <MicroStateView belief={state.microState} />}
      </section>

      <section className="rounded-lg border border-zinc-200 bg-white p-3">
        <h3 className="mb-2 text-xs font-semibold uppercase tracking-wide text-zinc-500">
          Tool calls (last turn)
        </h3>
        {!lastTurn && <p className="text-sm text-zinc-400">Send a message to see tool calls.</p>}
        {lastTurn && lastTurn.toolCalls.length === 0 && (
          <p className="text-sm text-zinc-400">No tool calls in the last turn.</p>
        )}
        {lastTurn?.toolCalls.map((call, index) => (
          <details key={`${call.name}-${index}`} className="mb-1.5 rounded border border-zinc-200 px-2 py-1.5 text-xs">
            <summary className="cursor-pointer font-medium text-zinc-800">{call.name}</summary>
            <pre className="mt-1 overflow-x-auto rounded bg-zinc-50 p-1.5 text-[10px] text-zinc-600">
              {JSON.stringify({ args: call.arguments, result: call.result }, null, 2)}
            </pre>
          </details>
        ))}
      </section>

      <section className="rounded-lg border border-zinc-200 bg-white p-3">
        <h3 className="mb-2 text-xs font-semibold uppercase tracking-wide text-zinc-500">
          System events
        </h3>
        <div className="grid grid-cols-2 gap-2">
          {SYSTEM_EVENTS.map((event) => (
            <button
              key={event.type}
              disabled={!detail || busyEvent !== null}
              onClick={() => onFireEvent(event.type)}
              className="rounded-md border border-zinc-300 bg-white px-2 py-1.5 text-xs font-medium text-zinc-700 hover:bg-zinc-100 disabled:opacity-50"
            >
              {busyEvent === event.type ? "Firing…" : event.label}
            </button>
          ))}
        </div>
      </section>
    </aside>
  );
}

function Row({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div className="flex items-center justify-between gap-2">
      <dt className="text-zinc-500">{label}</dt>
      <dd className="text-right font-medium text-zinc-800">{children}</dd>
    </div>
  );
}

function MicroStateView({ belief }: { belief: NonNullable<ConversationStateRecord["microState"]> }) {
  const dimensions = ["atp", "wtp", "trust", "cooperation", "urgency", "phase"] as const;
  return (
    <div className="space-y-2">
      {dimensions.map((dimension) => {
        const entries = Object.entries(belief[dimension] ?? {}).sort((a, b) => b[1] - a[1]);
        const top = entries[0];
        if (!top) return null;
        return (
          <div key={dimension}>
            <div className="flex justify-between text-xs">
              <span className="font-medium uppercase text-zinc-500">{dimension}</span>
              <span className="text-zinc-700">
                {top[0]} · {(top[1] * 100).toFixed(0)}%
              </span>
            </div>
            <div className="mt-0.5 h-1.5 overflow-hidden rounded-full bg-zinc-100">
              <div
                className="h-full rounded-full bg-emerald-500"
                style={{ width: `${Math.round(top[1] * 100)}%` }}
              />
            </div>
          </div>
        );
      })}
      {belief.meta && (
        <p className="text-[10px] text-zinc-400">
          confidence {(belief.meta.confidence * 100).toFixed(0)}% · entropy{" "}
          {belief.meta.entropy.toFixed(2)}
        </p>
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------
// New-conversation picker (4 seeded demo borrowers)
// ---------------------------------------------------------------------------

function BorrowerPicker({
  borrowers,
  onPick,
  onClose,
}: {
  borrowers: DemoBorrowerOption[];
  onPick: (profileId: string) => void;
  onClose: () => void;
}) {
  return (
    <div
      className="fixed inset-0 z-10 flex items-center justify-center bg-black/40"
      onClick={onClose}
    >
      <div
        className="w-full max-w-md rounded-xl bg-white p-5 shadow-xl"
        onClick={(event) => event.stopPropagation()}
      >
        <div className="mb-3 flex items-center justify-between">
          <h2 className="text-sm font-semibold text-zinc-900">New conversation</h2>
          <button onClick={onClose} className="text-zinc-400 hover:text-zinc-600">
            ✕
          </button>
        </div>
        <p className="mb-3 text-xs text-zinc-500">
          Pick one of the seeded demo borrowers. A fresh conversation is created with its
          own state and history.
        </p>
        <div className="space-y-2">
          {borrowers.map((borrower) => (
            <button
              key={borrower.profileId}
              onClick={() => onPick(borrower.profileId)}
              className="block w-full rounded-lg border border-zinc-200 px-4 py-3 text-left hover:border-emerald-400 hover:bg-emerald-50"
            >
              <div className="flex items-center justify-between">
                <span className="text-sm font-medium text-zinc-900">{borrower.fullName}</span>
                <span className="text-xs text-zinc-500">DPD {borrower.dpd}</span>
              </div>
              <div className="mt-0.5 text-xs text-zinc-500">
                {String(borrower.metadata.city ?? "")} · {String(borrower.metadata.product ?? "").replaceAll("_", " ")} ·
                POS ₹{borrower.pos.toLocaleString("en-IN")} · {borrower.preferredLanguage}
              </div>
            </button>
          ))}
        </div>
      </div>
    </div>
  );
}
