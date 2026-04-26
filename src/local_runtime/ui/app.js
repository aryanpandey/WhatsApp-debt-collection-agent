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

let currentSnapshot = null;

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

refreshState();
