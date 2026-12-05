const messagesEl = document.getElementById("messages");
const welcomeEl = document.getElementById("welcome");
const form = document.getElementById("composer");
const input = document.getElementById("question");
const sendBtn = document.getElementById("send");
const newChatBtn = document.getElementById("new-chat");
const modelPill = document.getElementById("model-pill");
const suggestions = document.getElementById("suggestions");

let conversationId = null;
let busy = false;

function escapeHtml(text) {
  return text
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

/** Turn [1] markers into styled superscript-like tags (numbers only). */
function formatAnswer(text) {
  const safe = escapeHtml(text);
  return safe.replace(/\[(\d+)\]/g, '<sup class="cite-ref">[$1]</sup>');
}

function appendUser(text) {
  welcomeEl.hidden = true;
  messagesEl.hidden = false;
  const row = document.createElement("div");
  row.className = "msg-row user";
  row.innerHTML = `<div class="bubble">${escapeHtml(text)}</div>`;
  messagesEl.appendChild(row);
  scrollChat();
}

function appendTyping() {
  const row = document.createElement("div");
  row.className = "msg-row assistant";
  row.dataset.typing = "1";
  row.innerHTML = `
    <div class="bubble">
      <span class="typing" aria-label="Loading"><span></span><span></span><span></span></span>
    </div>`;
  messagesEl.appendChild(row);
  scrollChat();
  return row;
}

function removeTyping(row) {
  row?.remove();
}

function appendAssistant(data) {
  const row = document.createElement("div");
  row.className = "msg-row assistant";

  const meta =
    data.search_query && data.search_query !== data._userQuestion
      ? `<div class="meta-line">Searched: ${escapeHtml(data.search_query)}</div>`
      : `<div class="meta-line">${escapeHtml(data.model)}</div>`;

  const bubbleClass = data.refused ? "bubble refused" : "bubble";
  let citesHtml = "";
  if (data.citations?.length) {
    citesHtml = `<div class="citations">${data.citations
      .map(
        (c) => `
      <article class="cite-card">
        <header>
          <span class="cite-rank">[${c.rank}]</span>
          <span class="cite-doc">${escapeHtml(c.document)}</span>
          ${c.status === "superseded" ? '<span class="status-superseded">Superseded</span>' : ""}
        </header>
        <div class="cite-section">${escapeHtml(c.section || "")}</div>
        <p class="cite-snippet">${escapeHtml(c.snippet)}</p>
      </article>`
      )
      .join("")}</div>`;
  }

  row.innerHTML = `
    ${meta}
    <div class="${bubbleClass}">${formatAnswer(data.answer)}</div>
    ${citesHtml}`;
  messagesEl.appendChild(row);
  scrollChat();
}

function appendError(message) {
  const row = document.createElement("div");
  row.className = "msg-row assistant";
  row.innerHTML = `<div class="error-banner">${escapeHtml(message)}</div>`;
  messagesEl.appendChild(row);
  scrollChat();
}

function scrollChat() {
  const panel = document.getElementById("chat-panel");
  panel.scrollTop = panel.scrollHeight;
}

function setBusy(on) {
  busy = on;
  sendBtn.disabled = on;
  input.disabled = on;
}

async function sendQuestion(text) {
  const question = text.trim();
  if (!question || busy) return;

  appendUser(question);
  input.value = "";
  input.style.height = "auto";
  setBusy(true);
  const typingRow = appendTyping();

  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, conversation_id: conversationId }),
    });
    const body = await res.json().catch(() => ({}));
    removeTyping(typingRow);
    if (!res.ok) {
      appendError(body.detail || "Request failed. Please try again.");
      return;
    }
    conversationId = body.conversation_id;
    body._userQuestion = question;
    appendAssistant(body);
  } catch {
    removeTyping(typingRow);
    appendError("Could not reach the server. Is python -m app.server running?");
  } finally {
    setBusy(false);
    input.focus();
  }
}

form.addEventListener("submit", (e) => {
  e.preventDefault();
  sendQuestion(input.value);
});

input.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    form.requestSubmit();
  }
});

input.addEventListener("input", () => {
  input.style.height = "auto";
  input.style.height = `${Math.min(input.scrollHeight, 140)}px`;
});

newChatBtn.addEventListener("click", () => {
  conversationId = null;
  messagesEl.innerHTML = "";
  messagesEl.hidden = true;
  welcomeEl.hidden = false;
  input.focus();
});

suggestions.addEventListener("click", (e) => {
  const btn = e.target.closest(".chip");
  if (!btn) return;
  sendQuestion(btn.dataset.q || "");
});

fetch("/api/health")
  .then((r) => r.json())
  .then((d) => {
    modelPill.textContent = d.answer_model?.replace("models/", "") || "gemini-lite";
  })
  .catch(() => {
    modelPill.textContent = "offline";
  });

input.focus();