"use strict";

const $ = (id) => document.getElementById(id);
const dom = {
  messages: $("messages"),
  composer: $("composer"),
  input: $("prompt-input"),
  sendBtn: $("send-btn"),
  toneBtn: $("tone-btn"),
  backendSelect: $("backend-select"),
  timersBtn: $("timers-btn"),
  timerBadge: $("timer-badge"),
  statsBtn: $("stats-btn"),
  resetBtn: $("reset-btn"),
  drawer: $("drawer"),
  backdrop: $("drawer-backdrop"),
  drawerTitle: $("drawer-title"),
  drawerBody: $("drawer-body"),
  drawerClose: $("drawer-close"),
};

const FILLER_LABELS = {
  tier3: "Thinking carefully...",
  tier4: "Asking Gemini...",
  tool: "Running tool...",
};

let tone = "neutral";
let backend = "hybrid";
let abortController = null;
let resetting = false;
let drawerMode = null;
let timerTickId = null;
let timerSnapshot = [];
let timerSyncedAt = 0;
let timersLoaded = false;
let refreshingTimers = false;

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) {
    node.className = className;
  }
  if (text !== undefined) {
    node.textContent = text;
  }
  return node;
}

function formatDuration(sec) {
  const s = Math.max(0, Math.floor(sec));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const r = s % 60;
  const pad = (n) => String(n).padStart(2, "0");
  return h > 0 ? `${h}:${pad(m)}:${pad(r)}` : `${pad(m)}:${pad(r)}`;
}

function scrollToBottom() {
  dom.messages.scrollTop = dom.messages.scrollHeight;
}

function syncViewport(shouldScroll) {
  const vv = window.visualViewport;
  if (!vv) {
    return;
  }
  const rootStyle = document.documentElement.style;
  rootStyle.setProperty("--app-h", `${vv.height}px`);
  rootStyle.setProperty("--app-top", `${vv.offsetTop}px`);
  if (shouldScroll) {
    scrollToBottom();
  }
}

function updateToneUI() {
  const isSassy = tone === "sassy";
  dom.toneBtn.textContent = isSassy ? "Sassy" : "Neutral";
  dom.toneBtn.classList.toggle("sassy", isSassy);
  dom.toneBtn.setAttribute("aria-pressed", String(isSassy));
}

function updateTimerBadge(count) {
  dom.timerBadge.textContent = String(count);
  dom.timerBadge.hidden = count <= 0;
}

function setStreaming(active) {
  dom.sendBtn.textContent = active ? "Stop" : "Send";
  dom.sendBtn.classList.toggle("stop", active);
  dom.sendBtn.type = active ? "button" : "submit";
  dom.resetBtn.disabled = active || resetting;
}

function appendBubble(role, text) {
  const wrap = el("div", `msg ${role}`);
  wrap.appendChild(el("div", "msg-bubble", text));
  dom.messages.appendChild(wrap);
  scrollToBottom();
}

function createAssistantView() {
  const wrap = el("div", "msg assistant");
  const statusEl = el("div", "msg-status");
  const bubbleEl = el("div", "msg-bubble");
  const errorEl = el("div", "msg-error");
  const metaEl = el("div", "msg-meta");
  statusEl.hidden = true;
  errorEl.hidden = true;
  metaEl.hidden = true;
  wrap.append(statusEl, bubbleEl, errorEl, metaEl);
  dom.messages.appendChild(wrap);
  scrollToBottom();
  return { statusEl, bubbleEl, errorEl, metaEl };
}

function formatMeta(data) {
  const parts = [data.route_taken, data.model_name].filter(Boolean);
  if (typeof data.ttft_ms === "number") {
    parts.push(`TTFT ${Math.round(data.ttft_ms)}ms`);
  }
  if (typeof data.e2e_ms === "number") {
    parts.push(`${Math.round(data.e2e_ms)}ms`);
  }
  if (Array.isArray(data.tool_calls) && data.tool_calls.length > 0) {
    const names = data.tool_calls.map((tc) => (tc.ok ? tc.name : `${tc.name}!`));
    parts.push(`tools: ${names.join(", ")}`);
  }
  return parts.join(" · ");
}

function parseSseFrame(rawFrame) {
  let eventName = "message";
  const dataLines = [];
  for (const line of rawFrame.split("\n")) {
    if (line.startsWith("event:")) {
      eventName = line.slice(6).trim();
    } else if (line.startsWith("data:")) {
      dataLines.push(line.slice(5).trimStart());
    }
  }
  if (dataLines.length === 0) {
    return null;
  }
  try {
    const parsed = JSON.parse(dataLines.join("\n"));
    if (!parsed || typeof parsed !== "object") {
      return null;
    }
    return { event: eventName, data: parsed };
  } catch {
    return null;
  }
}

async function readErrorMessage(resp) {
  try {
    const body = await resp.json();
    if (body && typeof body.error === "string") {
      return body.error;
    }
  } catch {
    // Non-JSON error body
  }
  return `Request failed (${resp.status}).`;
}

async function sendMessage() {
  const message = dom.input.value.trim();
  if (!message || abortController || resetting) {
    return;
  }
  dom.input.value = "";
  dom.input.style.height = "auto";
  appendBubble("user", message);

  const view = createAssistantView();
  const controller = new AbortController();
  abortController = controller;
  setStreaming(true);
  let replyText = "";
  let statusIsFiller = false;

  const clearFillerStatus = () => {
    if (statusIsFiller) {
      view.statusEl.hidden = true;
      statusIsFiller = false;
    }
  };

  const handleEvent = (frame) => {
    const parsed = parseSseFrame(frame);
    if (!parsed) {
      return;
    }
    const { event, data } = parsed;
    if (event === "status") {
      statusIsFiller = data.kind === "filler";
      const label = statusIsFiller
        ? (Object.hasOwn(FILLER_LABELS, data.filler) ? FILLER_LABELS[data.filler] : "Working...")
        : (typeof data.message === "string" ? data.message : "");
      view.statusEl.textContent = label;
      view.statusEl.hidden = !label;
    } else if (event === "token" && typeof data.text === "string") {
      clearFillerStatus();
      replyText += data.text;
      view.bubbleEl.textContent = replyText;
    } else if (event === "done") {
      if (!replyText && typeof data.text === "string") {
        replyText = data.text;
        view.bubbleEl.textContent = replyText;
      }
      clearFillerStatus();
      if (data.stopped && !replyText) {
        view.bubbleEl.textContent = "Stopped.";
      }
      const meta = formatMeta(data);
      if (meta) {
        view.metaEl.textContent = meta;
        view.metaEl.hidden = false;
      }
      if (data.ended_chat) {
        appendBubble("system", "Session closed — next message starts fresh.");
      }
    } else if (event === "error") {
      clearFillerStatus();
      view.errorEl.textContent = typeof data.error === "string"
        ? data.error
        : "Failed to generate reply.";
      view.errorEl.hidden = false;
    }
    scrollToBottom();
  };

  try {
    const resp = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message, tone, backend }),
      signal: controller.signal,
    });
    if (!resp.ok || !resp.body) {
      view.errorEl.textContent = await readErrorMessage(resp);
      view.errorEl.hidden = false;
      scrollToBottom();
      return;
    }
    const reader = resp.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) {
        break;
      }
      buffer = (buffer + decoder.decode(value, { stream: true })).replace(/\r\n/g, "\n");
      const frames = buffer.split("\n\n");
      buffer = frames.pop() || "";
      for (const frame of frames) {
        if (frame.trim()) {
          handleEvent(frame);
        }
      }
    }
    buffer = (buffer + decoder.decode()).replace(/\r\n/g, "\n");
    if (buffer.trim()) {
      handleEvent(buffer);
    }
  } catch (err) {
    if (err && err.name === "AbortError") {
      view.statusEl.textContent = "Stopped.";
      view.statusEl.hidden = false;
    } else {
      clearFillerStatus();
      view.errorEl.textContent = "Connection error.";
      view.errorEl.hidden = false;
    }
    scrollToBottom();
  } finally {
    if (abortController === controller) {
      abortController = null;
    }
    setStreaming(false);
    fetchTimers();
  }
}

function renderTimers() {
  if (drawerMode !== "timers") {
    return;
  }
  if (!timersLoaded) {
    dom.drawerBody.replaceChildren(el("p", "empty", "Loading..."));
    return;
  }
  dom.drawerBody.replaceChildren();
  const elapsed = (Date.now() - timerSyncedAt) / 1000;
  if (timerSnapshot.length === 0) {
    dom.drawerBody.appendChild(el("p", "empty", "No active timers."));
    return;
  }
  let expired = false;
  for (const item of timerSnapshot) {
    const rem = Math.max(0, Math.ceil(item.remaining_seconds - elapsed));
    if (rem === 0 && item.remaining_seconds > 0) {
      expired = true;
    }
    const row = el("div", "timer-row");
    const info = el("div");
    info.append(
      el("div", "timer-name", item.name),
      el("div", "timer-rem", `${formatDuration(rem)} left`)
    );
    const cancelBtn = el("button", "btn btn-danger", "Cancel");
    cancelBtn.type = "button";
    cancelBtn.addEventListener("click", () => deleteTimer(item.name));
    row.append(info, cancelBtn);
    dom.drawerBody.appendChild(row);
  }
  if (expired && !refreshingTimers) {
    fetchTimers();
  }
}

async function fetchTimers() {
  refreshingTimers = true;
  try {
    const resp = await fetch("/api/timers");
    if (!resp.ok) {
      return;
    }
    const data = await resp.json();
    timerSnapshot = Array.isArray(data.timers) ? data.timers : [];
    timerSyncedAt = Date.now();
    timersLoaded = true;
    updateTimerBadge(timerSnapshot.length);
    renderTimers();
  } catch {
    // Ignore transient background poll failure
  } finally {
    refreshingTimers = false;
  }
}

async function deleteTimer(name) {
  try {
    await fetch(`/api/timers/${encodeURIComponent(name)}`, { method: "DELETE" });
    await fetchTimers();
  } catch {
    // Ignore transient delete failure
  }
}

async function renderStatsDrawer() {
  dom.drawerBody.replaceChildren(el("p", "empty", "Loading..."));
  try {
    const [hResp, sResp] = await Promise.all([fetch("/api/health"), fetch("/api/stats")]);
    if (!hResp.ok || !sResp.ok) {
      throw new Error("fetch failed");
    }
    const [health, stats] = await Promise.all([hResp.json(), sResp.json()]);
    if (drawerMode !== "stats") {
      return;
    }
    const grid = el("div", "health-grid");
    const cards = [
      ["RSS Memory", typeof health.rss_mb === "number" ? `${health.rss_mb.toFixed(1)} MB` : "n/a"],
      [
        "SoC Temp",
        typeof health.soc_temp_c === "number" ? `${health.soc_temp_c.toFixed(1)} °C` : "n/a",
      ],
      ["Throttled", health.throttled_flags || "n/a"],
      ["Active Timers", String(health.active_timers ?? 0)],
    ];
    for (const [label, val] of cards) {
      const card = el("div", "health-card");
      card.append(el("div", "health-label", label), el("div", "health-val", val));
      grid.appendChild(card);
    }
    dom.drawerBody.replaceChildren(grid, el("pre", "stats-pre", stats.report || ""));
  } catch {
    if (drawerMode === "stats") {
      dom.drawerBody.replaceChildren(el("p", "msg-error", "Failed to load Pi health or stats."));
    }
  }
}

function setDrawer(mode) {
  drawerMode = mode;
  const open = mode !== null;
  dom.drawer.hidden = !open;
  dom.backdrop.hidden = !open;
  dom.drawer.setAttribute("aria-hidden", String(!open));
  clearInterval(timerTickId);
  timerTickId = null;
  if (!open) {
    return;
  }
  dom.drawerTitle.textContent = mode === "timers" ? "Active Timers" : "Pi Health & Stats";
  if (mode === "timers") {
    renderTimers();
    fetchTimers();
    timerTickId = setInterval(renderTimers, 1000);
  } else {
    renderStatsDrawer();
  }
}

async function init() {
  syncViewport(false);
  if (window.visualViewport) {
    window.visualViewport.addEventListener("resize", () => syncViewport(true));
    window.visualViewport.addEventListener("scroll", () => syncViewport(false));
  }
  try {
    const resp = await fetch("/api/health");
    if (resp.ok) {
      const health = await resp.json();
      if (health.default_tone === "neutral" || health.default_tone === "sassy") {
        tone = health.default_tone;
        updateToneUI();
      }
      if (["hybrid", "local", "gemini"].includes(health.default_backend)) {
        backend = health.default_backend;
        dom.backendSelect.value = backend;
      }
      if (typeof health.active_timers === "number") {
        updateTimerBadge(health.active_timers);
      }
    }
  } catch {
    // Keep client defaults if startup probe fails
  }
}

dom.toneBtn.addEventListener("click", () => {
  tone = tone === "neutral" ? "sassy" : "neutral";
  updateToneUI();
});
dom.backendSelect.addEventListener("change", () => {
  backend = dom.backendSelect.value;
});
dom.timersBtn.addEventListener("click", () => setDrawer("timers"));
dom.statsBtn.addEventListener("click", () => setDrawer("stats"));
dom.drawerClose.addEventListener("click", () => setDrawer(null));
dom.backdrop.addEventListener("click", () => setDrawer(null));
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && drawerMode) {
    setDrawer(null);
  }
});

dom.resetBtn.addEventListener("click", async () => {
  if (abortController || resetting) {
    return;
  }
  resetting = true;
  dom.resetBtn.disabled = true;
  try {
    const resp = await fetch("/api/reset", { method: "POST" });
    if (resp.ok) {
      dom.messages.replaceChildren();
      appendBubble("system", "Session reset.");
    } else {
      appendBubble("system", "Failed to reset session.");
    }
  } catch {
    appendBubble("system", "Failed to reset session.");
  } finally {
    resetting = false;
    dom.resetBtn.disabled = Boolean(abortController);
  }
});

dom.sendBtn.addEventListener("click", () => {
  if (abortController) {
    abortController.abort();
  }
});

dom.composer.addEventListener("submit", (e) => {
  e.preventDefault();
  if (abortController) {
    abortController.abort();
  } else {
    sendMessage();
  }
});

dom.input.addEventListener("input", () => {
  dom.input.style.height = "auto";
  dom.input.style.height = `${Math.min(dom.input.scrollHeight, 120)}px`;
});

dom.input.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing && e.keyCode !== 229) {
    e.preventDefault();
    if (!abortController && !resetting) {
      sendMessage();
    }
  }
});

init();
