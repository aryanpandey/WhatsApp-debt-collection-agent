const conversationInput = document.getElementById("conversationId");
const loadBtn = document.getElementById("loadBtn");
const resetBtn = document.getElementById("resetBtn");
const chatForm = document.getElementById("chatForm");
const chatInput = document.getElementById("chatInput");
const chatMessages = document.getElementById("chatMessages");
const stateSummary = document.getElementById("stateSummary");
const metrics = document.getElementById("metrics");
const modelVersions = document.getElementById("modelVersions");
const executionFlow = document.getElementById("executionFlow");
const evalHistory = document.getElementById("evalHistory");
const traces = document.getElementById("traces");
const modelUpdates = document.getElementById("modelUpdates");
const sidebarList = document.getElementById("sidebarList");
const confirmPaymentBtn = document.getElementById("confirmPaymentBtn");
const sidebarSearch = document.getElementById("sidebarSearch");
const refreshSidebarBtn = document.getElementById("refreshSidebarBtn");
const newChatBtn = document.getElementById("newChatBtn");

let currentSnapshot = null;
let conversationSummaries = [];

document.querySelectorAll(".tab").forEach((button) => {
  button.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((tab) => tab.classList.remove("active"));
    document.querySelectorAll(".view").forEach((view) => view.classList.remove("active"));
    button.classList.add("active");
    document.getElementById(button.dataset.target).classList.add("active");
  });
});

loadBtn.addEventListener("click", async () => {
  await refreshState();
});

resetBtn.addEventListener("click", async () => {
  const conversationId = conversationInput.value.trim() || "aryan-pandey";
  await fetch("/api/reset", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ conversation_id: conversationId }),
  });
  await refreshState();
  fetchConversationHistory();
});

confirmPaymentBtn.addEventListener("click", async () => {
  const conversationId = conversationInput.value.trim() || "aryan-pandey";
  confirmPaymentBtn.disabled = true;
  try {
    const response = await fetch("/api/confirm-payment", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ conversation_id: conversationId }),
    });
    if (!response.ok) {
      const payload = await response.json();
      throw new Error(payload.detail || "Failed to confirm payment.");
    }
    const payload = await response.json();
    currentSnapshot = payload.snapshot;
    renderAll(currentSnapshot);
    fetchConversationHistory();
  } catch (error) {
    alert(error.message);
    if (currentSnapshot) updateConfirmPaymentButton(currentSnapshot.conversation.spec_state);
  }
});

chatForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const message = chatInput.value.trim();
  if (!message) return;
  const conversationId = conversationInput.value.trim() || "aryan-pandey";

  chatInput.value = "";
  chatInput.disabled = true;

  appendBubble(message, "user");
  const typingEl = appendTypingIndicator();

  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ conversation_id: conversationId, message }),
    });
    if (!response.ok) {
      const payload = await response.json();
      throw new Error(payload.detail || "Failed to send message.");
    }
    const payload = await response.json();
    currentSnapshot = payload.snapshot;
    renderAll(currentSnapshot);
    fetchConversationHistory();
  } catch (error) {
    typingEl.remove();
    alert(error.message);
  } finally {
    chatInput.disabled = false;
    chatInput.focus();
  }
});

async function refreshState() {
  const conversationId = conversationInput.value.trim() || "aryan-pandey";
  const response = await fetch(`/api/state?conversation_id=${encodeURIComponent(conversationId)}`);
  currentSnapshot = await response.json();
  renderAll(currentSnapshot);
  renderSidebar();
}

function renderAll(snapshot) {
  renderKV(stateSummary, {
    conversation_id: snapshot.conversation.conversation_id,
    borrower_name: snapshot.conversation.borrower_name,
    spec_state: snapshot.conversation.spec_state,
    execution_state: snapshot.conversation.execution_state,
    dpd: snapshot.conversation.dpd,
    pos: snapshot.conversation.pos,
    tos: snapshot.conversation.tos,
    settlement_floor: snapshot.conversation.settlement_floor,
    quoted_amount: snapshot.conversation.quoted_amount ?? "-",
    turn_counter: snapshot.conversation.turn_counter,
  });

  renderMessages(snapshot.messages || []);
  renderKV(metrics, snapshot.metrics || {});
  renderKV(modelVersions, snapshot.model_versions || {});
  renderExecutionFlow(snapshot.execution_flow || []);
  renderEvalHistory(snapshot.eval_history || []);
  renderTraces(snapshot.traces || []);
  renderModelUpdates(snapshot.model_updates || []);
  updateConfirmPaymentButton(snapshot.conversation.spec_state);
}

function updateConfirmPaymentButton(specState) {
  const enabled = specState === "amount_pending";
  confirmPaymentBtn.disabled = !enabled;
  confirmPaymentBtn.title = enabled
    ? "Click to confirm the borrower's payment"
    : "Available when conversation reaches amount_pending state";
}

function renderKV(container, data) {
  const lines = Object.entries(data)
    .map(
      ([key, value]) =>
        `<div class="k">${escapeHtml(key)}</div><div>${escapeHtml(formatValue(value))}</div>`
    )
    .join("");
  container.innerHTML = lines || `<div class="muted">No data.</div>`;
}

function renderMessages(messages) {
  if (!messages.length) {
    chatMessages.innerHTML = `<div class="muted">No messages yet.</div>`;
    return;
  }
  chatMessages.innerHTML = messages
    .map(
      (msg) => `
        <div class="bubble ${escapeHtml(msg.role)}">
          <div>${escapeHtml(msg.text)}</div>
          <div class="meta">turn ${msg.turn} • ${escapeHtml(msg.role)} • state: ${escapeHtml(msg.state)}</div>
        </div>
      `
    )
    .join("");
  chatMessages.scrollTop = chatMessages.scrollHeight;
}

function renderExecutionFlow(flow) {
  if (!flow.length) {
    executionFlow.innerHTML = `<div class="muted">No flow history yet.</div>`;
    return;
  }

  const rows = flow
    .slice()
    .reverse()
    .map((item) => {
      const transitions = (item.transitions || [])
        .map((t) => `${t.from_state} → ${t.to_state} (${t.reason})`)
        .join("<br/>");
      const actions = (item.actions || [])
        .map((a) => `${a.action}${a.params ? ` ${JSON.stringify(a.params)}` : ""}`)
        .join("<br/>");
      const cls = item.classification ? `${item.classification.label} (${item.classification.confidence})` : "-";
      const policy = item.policy ? `${item.policy.strategy}` : "-";
      return `
        <tr>
          <td>${item.turn}</td>
          <td>${escapeHtml(item.state_before)}</td>
          <td>${escapeHtml(item.state_after)}</td>
          <td>${escapeHtml(cls)}</td>
          <td>${escapeHtml(policy)}</td>
          <td>${transitions || "-"}</td>
          <td>${actions || "-"}</td>
          <td>${item.compliance ? escapeHtml(JSON.stringify(item.compliance)) : "-"}</td>
        </tr>
      `;
    })
    .join("");

  executionFlow.innerHTML = `
    <div class="tableWrap">
      <table>
        <thead>
          <tr>
            <th>Turn</th>
            <th>From</th>
            <th>To</th>
            <th>Classification</th>
            <th>Policy</th>
            <th>Transitions</th>
            <th>Actions</th>
            <th>Compliance</th>
          </tr>
        </thead>
        <tbody>${rows}</tbody>
      </table>
    </div>
  `;
}

function renderTraces(traceItems) {
  if (!traceItems.length) {
    traces.innerHTML = `<div class="muted">No traces yet.</div>`;
    return;
  }
  traces.innerHTML = traceItems
    .slice()
    .reverse()
    .map((trace) => {
      const steps = (trace.steps || [])
        .map(
          (step) => `
            <li>
              <strong>${escapeHtml(step.step)}</strong>
              <div class="muted">${escapeHtml(JSON.stringify(step.output))}</div>
            </li>
          `
        )
        .join("");
      return `
        <div class="trace">
          <div><strong>Turn ${trace.turn}</strong> • trace ${trace.trace_id}</div>
          <div class="muted">${escapeHtml(trace.started_at)} → ${escapeHtml(trace.completed_at)}</div>
          <ul>${steps}</ul>
        </div>
      `;
    })
    .join("");
}

function renderEvalHistory(items) {
  if (!items.length) {
    evalHistory.innerHTML = `<div class="muted">No evaluation history yet.</div>`;
    return;
  }
  evalHistory.innerHTML = items
    .slice()
    .reverse()
    .map((item) => {
      const violations = (item.violations || [])
        .map((violation) => `${escapeHtml(violation.rule)}: ${escapeHtml(violation.explanation)}`)
        .join("<br/>");
      return `
        <div class="trace">
          <div><strong>Turn ${item.turn}</strong> • quality ${formatValue(item.quality_score)} • risk ${formatValue(item.risk_score)}</div>
          <div>${escapeHtml(item.summary || "")}</div>
          <div class="muted">${violations || "No violations."}</div>
        </div>
      `;
    })
    .join("");
}

function renderModelUpdates(items) {
  if (!items.length) {
    modelUpdates.innerHTML = `<div class="muted">No updates recorded.</div>`;
    return;
  }
  modelUpdates.innerHTML = items
    .slice()
    .reverse()
    .map(
      (item) => `
        <div class="update">
          <div><strong>${escapeHtml(item.component)}</strong> → ${escapeHtml(item.version)}</div>
          <div>${escapeHtml(item.description)}</div>
          <div class="muted">${escapeHtml(item.timestamp)}</div>
        </div>
      `
    )
    .join("");
}

function appendBubble(text, role) {
  const wrapper = document.createElement("div");
  wrapper.className = `bubble ${role}`;
  wrapper.innerHTML = `<div>${escapeHtml(text)}</div>`;
  chatMessages.appendChild(wrapper);
  chatMessages.scrollTop = chatMessages.scrollHeight;
  return wrapper;
}

function appendTypingIndicator() {
  const wrapper = document.createElement("div");
  wrapper.className = "bubble agent typing-indicator";
  wrapper.innerHTML = `<div class="dots">
    <span class="dot"></span>
    <span class="dot"></span>
    <span class="dot"></span>
  </div>`;
  chatMessages.appendChild(wrapper);
  chatMessages.scrollTop = chatMessages.scrollHeight;
  return wrapper;
}

function formatValue(value) {
  if (value === null || value === undefined) return "-";
  if (typeof value === "object") return JSON.stringify(value);
  return String(value);
}

function escapeHtml(input) {
  return String(input)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

async function fetchConversationHistory() {
  try {
    const response = await fetch("/api/conversations/history");
    const data = await response.json();
    conversationSummaries = data.conversations || [];
    renderSidebar();
  } catch (error) {
    sidebarList.innerHTML = `<div class="sidebar-empty">Failed to load conversations.</div>`;
  }
}

function renderSidebar(filter) {
  const query = (filter || sidebarSearch.value || "").toLowerCase();
  const currentId = conversationInput.value.trim();
  const filtered = conversationSummaries.filter((c) => {
    if (!query) return true;
    return (
      c.conversation_id.toLowerCase().includes(query) ||
      (c.borrower_name || "").toLowerCase().includes(query) ||
      (c.spec_state || "").toLowerCase().includes(query)
    );
  });

  if (!filtered.length) {
    sidebarList.innerHTML = `<div class="sidebar-empty">${query ? "No matching conversations." : "No conversations yet."}</div>`;
    return;
  }

  sidebarList.innerHTML = filtered
    .map((c) => {
      const isActive = c.conversation_id === currentId;
      const timeLabel = c.last_activity ? formatRelativeTime(c.last_activity) : "no activity";
      const stateClass = (c.spec_state || "").replace(/\s+/g, "_").toLowerCase();
      const preview = c.last_message
        ? `${c.last_message_role === "agent" ? "Agent: " : "User: "}${escapeHtml(c.last_message)}`
        : "No messages yet";

      return `
        <div class="sidebar-item${isActive ? " active" : ""}" data-cid="${escapeHtml(c.conversation_id)}">
          <div class="sidebar-item-name">${escapeHtml(c.borrower_name || "-")}</div>
          <div class="sidebar-item-id">${escapeHtml(c.conversation_id)}</div>
          <div class="sidebar-item-meta">
            <span class="sidebar-state-badge ${stateClass}">${escapeHtml(c.spec_state || "-")}</span>
            <span>${c.turn_count} turn${c.turn_count !== 1 ? "s" : ""}</span>
            <span>${timeLabel}</span>
          </div>
          <div class="sidebar-item-preview">${preview}</div>
        </div>
      `;
    })
    .join("");

  sidebarList.querySelectorAll(".sidebar-item").forEach((item) => {
    item.addEventListener("click", () => {
      const cid = item.dataset.cid;
      conversationInput.value = cid;
      refreshState();
      renderSidebar();
    });
  });
}

function formatRelativeTime(isoString) {
  if (!isoString) return "";
  const date = new Date(isoString);
  const now = new Date();
  const diffMs = now - date;
  const diffSec = Math.floor(diffMs / 1000);
  if (diffSec < 60) return "just now";
  const diffMin = Math.floor(diffSec / 60);
  if (diffMin < 60) return `${diffMin}m ago`;
  const diffHr = Math.floor(diffMin / 60);
  if (diffHr < 24) return `${diffHr}h ago`;
  const diffDay = Math.floor(diffHr / 24);
  if (diffDay < 7) return `${diffDay}d ago`;
  return date.toLocaleDateString();
}

sidebarSearch.addEventListener("input", () => renderSidebar());
refreshSidebarBtn.addEventListener("click", () => fetchConversationHistory());

newChatBtn.addEventListener("click", async () => {
  const id = prompt("Enter a conversation ID for the new chat:");
  if (!id || !id.trim()) return;
  const conversationId = id.trim();
  conversationInput.value = conversationId;
  await fetch("/api/reset", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ conversation_id: conversationId }),
  });
  await refreshState();
  fetchConversationHistory();
});

fetchConversationHistory();
refreshState();
