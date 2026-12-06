import { icon, money, node } from "../ui.js";

const $ = (selector) => document.querySelector(selector);
const all = (selector) => [...document.querySelectorAll(selector)];

for (const placeholder of all("[data-icon]")) {
  placeholder.replaceWith(icon(placeholder.dataset.icon, placeholder.className));
}

const stateLabels = {
  NEEDS_CLARIFICATION: "Needs clarification",
  POLICY_WARNING: "Policy warning",
  AWAITING_CONFIRMATION: "Awaiting approval",
  EXECUTING: "Executing",
  PARTIAL: "Partial completion",
};

let allOrders = [];
let openRequests = [];
let activeCategory = "all";
let searchQuery = "";
let review = null;
let orderRefreshTimer;

function formatIst(iso) {
  if (!iso) return "—";
  const dt = new Date(iso);
  if (!Number.isFinite(dt.valueOf())) return iso;
  return (
    new Intl.DateTimeFormat("en-IN", {
      dateStyle: "medium",
      timeStyle: "short",
      timeZone: "Asia/Kolkata",
    }).format(dt) + " IST"
  );
}

function showAuth(errorMessage = "") {
  clearTimeout(orderRefreshTimer);
  if ($("#request-review").open) $("#request-review").close();
  $("#auth-view").hidden = false;
  $("#dash-view").hidden = true;
  $("#refresh-btn").hidden = true;
  $("#logout-btn").hidden = true;
  const errBox = $("#auth-error");
  if (errorMessage) {
    errBox.textContent = errorMessage;
    errBox.hidden = false;
  } else {
    errBox.hidden = true;
  }
  $("#password").focus();
}

function showDashboard() {
  $("#auth-view").hidden = true;
  $("#dash-view").hidden = false;
  $("#refresh-btn").hidden = false;
  $("#logout-btn").hidden = false;
}

async function fetchJson(url, options = {}) {
  const response = await fetch(url, {
    credentials: "same-origin",
    cache: "no-store",
    ...options,
  });
  if (response.status === 204) return null;
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    const err = new Error(typeof payload.detail === "string" ? payload.detail : "Request failed.");
    err.status = response.status;
    throw err;
  }
  return payload;
}

function renderKpis() {
  const totalSpend = allOrders.reduce((acc, row) => acc + (Number(row.amount_inr) || 0), 0);
  const cabCount = allOrders.filter((row) => row.category === "cab").length;
  const foodCount = allOrders.filter((row) => row.category === "food").length;
  const avgSpend = allOrders.length ? Math.round(totalSpend / allOrders.length) : 0;

  $("#kpi-spend").textContent = money(totalSpend);
  $("#kpi-orders").textContent = String(allOrders.length);
  $("#kpi-split").textContent = allOrders.length
    ? `${cabCount} cab · ${foodCount} food · avg ${money(avgSpend)}`
    : "0 cab · 0 food";
  $("#kpi-open").textContent = String(openRequests.length);
}

function buildTranscriptList(turns) {
  const list = node("div", undefined, "transcript-list");
  for (const t of turns) {
    const isUser = t.speaker === "user";
    const row = node("div", undefined, "transcript-turn " + (isUser ? "user" : "agent"));
    const meta = node("div", undefined, "transcript-meta");
    meta.append(
      node("strong", isUser ? "You" : "Silky", "transcript-who"),
      node("span", t.channel || "text"),
    );
    if (t.created_at) {
      meta.append(node("span", formatIst(t.created_at)));
    }
    row.append(meta, node("p", t.text || ""));
    list.append(row);
  }
  return list;
}

function renderOrdersTable() {
  const wrap = $("#orders-table-wrap");
  const q = searchQuery.trim().toLowerCase();
  const filtered = allOrders.filter((row) => {
    if (activeCategory !== "all" && row.category !== activeCategory) return false;
    if (!q) return true;
    return [row.order_id, row.vendor, row.summary, row.approved_by, row.category]
      .filter(Boolean)
      .some((val) => String(val).toLowerCase().includes(q));
  });

  if (!filtered.length) {
    wrap.replaceChildren(
      node(
        "div",
        allOrders.length ? "No orders match the current filter." : "No confirmed bookings recorded yet.",
        "empty-box",
      ),
    );
    return;
  }

  const table = document.createElement("table");
  const thead = table.createTHead().insertRow();
  for (const heading of [
    "Receipt ID",
    "Category",
    "Vendor & summary",
    "Amount",
    "Ledger",
    "GST status",
    "Approver",
    "Recorded time",
  ]) {
    const th = node("th", heading);
    th.scope = "col";
    thead.append(th);
  }

  const tbody = table.createTBody();
  for (const row of filtered) {
    const tr = tbody.insertRow();
    tr.insertCell().append(node("code", row.order_id));

    const catCell = tr.insertCell();
    catCell.append(node("span", row.category, "cat-badge " + row.category));

    const summaryCell = tr.insertCell();
    summaryCell.className = "summary-cell";
    summaryCell.append(node("strong", row.vendor || "—"));
    if (row.summary) summaryCell.append(node("span", row.summary));

    const turns = Array.isArray(row.turns) ? row.turns : [];
    let toggleBtn = null;
    if (turns.length) {
      toggleBtn = node("button", `Transcript (${turns.length})`, "transcript-toggle");
      toggleBtn.type = "button";
      summaryCell.append(toggleBtn);
    }

    const amountCell = tr.insertCell();
    amountCell.className = "num";
    amountCell.textContent = money(row.amount_inr || 0);
    const m = row.metrics;
    if (m && Number.isFinite(m.cap_pct)) {
      const bits = [`${m.cap_pct}% cap`];
      if (m.unit_price_inr) bits.push(`${money(m.unit_price_inr)}/head`);
      if (m.cost_per_km_inr) bits.push(`${money(m.cost_per_km_inr)}/km`);
      amountCell.append(node("small", bits.join(" · "), "row-metric"));
    }

    const ledgerCell = tr.insertCell();
    const isRecorded = row.ledger_status === "Recorded";
    ledgerCell.append(
      node("span", row.ledger_status || "Recorded", "status-badge " + (isRecorded ? "ok" : "warn")),
    );

    const gstCell = tr.insertCell();
    if (row.gst_status) {
      gstCell.append(node("span", row.gst_status, "status-badge ok"));
    } else {
      gstCell.textContent = "—";
    }

    tr.insertCell().textContent = row.approved_by || "—";
    tr.insertCell().textContent = formatIst(row.timestamp);

    if (toggleBtn && turns.length) {
      const transcriptTr = tbody.insertRow();
      transcriptTr.className = "transcript-row";
      transcriptTr.hidden = true;
      const td = transcriptTr.insertCell();
      td.colSpan = 8;
      td.append(buildTranscriptList(turns));
      toggleBtn.onclick = () => {
        const open = transcriptTr.hidden;
        transcriptTr.hidden = !open;
        toggleBtn.textContent = open ? "Hide transcript" : `Transcript (${turns.length})`;
      };
    }
  }

  wrap.replaceChildren(table);
}

function renderOpenRequests() {
  const list = $("#open-list");
  $("#open-count").textContent = `${openRequests.length} active`;
  if (!openRequests.length) {
    list.replaceChildren(node("div", "No open or pending requests across sessions.", "empty-box"));
    return;
  }

  const cards = openRequests.map((item) => {
    const card = node("div", undefined, "open-item");
    const head = node("div", undefined, "open-head");
    const stateLabel = stateLabels[item.state] || item.state;
    const isWarn = item.state === "POLICY_WARNING" || item.state === "PARTIAL";
    head.append(
      node("span", stateLabel, "status-badge " + (isWarn ? "warn" : "")),
      node("small", `Quote v${item.quote_version || 1}`),
    );
    card.append(head, node("p", item.message || "", "open-msg"));
    if (item.tasks?.length) {
      const chips = node("div", undefined, "open-tasks");
      for (const t of item.tasks) {
        const capHint = t.metrics?.cap_pct ? ` · ${t.metrics.cap_pct}% cap` : "";
        chips.append(
          node(
            "span",
            `${t.category.toUpperCase()} · ${t.summary} (${money(t.amount_inr)}${capHint})`,
            "task-chip",
          ),
        );
      }
      card.append(chips);
    }
    if (item.state === "AWAITING_CONFIRMATION" && item.tasks?.some((task) => !task.receipt_id)) {
      const actions = node("div", undefined, "review-actions");
      for (const [action, label] of [
        ["approve", "Approve"],
        ["reject", "Reject"],
      ]) {
        const button = node(
          "button",
          label,
          "btn sm " + (action === "approve" ? "primary" : "secondary"),
        );
        button.type = "button";
        button.onclick = () => openReview(item, action);
        actions.append(button);
      }
      card.append(actions);
    }
    if (Array.isArray(item.turns) && item.turns.length) {
      const det = document.createElement("details");
      det.className = "open-transcript";
      det.append(node("summary", `Conversation transcript (${item.turns.length} turns)`));
      det.append(buildTranscriptList(item.turns));
      card.append(det);
    }
    return card;
  });

  list.replaceChildren(...cards);
}

function openReview(item, action) {
  review = { item, action };
  const rejecting = action === "reject";
  const tasks = item.tasks.filter((task) => !task.receipt_id);
  $("#review-title").textContent = rejecting ? "Reject request?" : "Approve this quote?";
  $("#review-items").replaceChildren(
    ...tasks.map((task) => node("li", `${task.vendor} · ${task.summary} · ${money(task.amount_inr)}`)),
  );
  $("#review-total").textContent =
    "Total " + money(tasks.reduce((sum, task) => sum + task.amount_inr, 0));
  $("#review-policy").textContent = rejecting
    ? "Silky will close the request and show your decision in the conversation."
    : "The quote passed policy when issued. Silky checks current limits before booking.";
  $("#review-reason").value = "";
  $("#review-reason-field").hidden = !rejecting;
  $("#review-submit").textContent = rejecting ? "Reject request" : "Approve and book";
  $("#request-review").showModal();
}

$("#review-cancel").onclick = () => $("#request-review").close();
$("#request-review").addEventListener("close", () => {
  review = null;
});
$("#review-form").onsubmit = async (event) => {
  event.preventDefault();
  if (!review || $("#review-submit").disabled) return;
  const { item, action } = review;
  const dialog = $("#request-review");
  const feedback = $("#decision-status");
  $("#review-submit").disabled = true;
  $("#review-cancel").disabled = true;
  feedback.textContent = "";
  try {
    const result = await fetchJson(
      "/api/dashboard/requests/" + encodeURIComponent(item.session_id) + "/decision",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          action,
          quote_version: item.quote_version,
          reason: action === "reject" ? $("#review-reason").value.trim() : null,
        }),
      },
    );
    feedback.textContent = result.message;
  } catch (error) {
    feedback.textContent = error.message;
  } finally {
    dialog.close();
    $("#review-submit").disabled = false;
    $("#review-cancel").disabled = false;
    await loadDashboard({ office: false });
    if (!$("#dash-view").hidden) feedback.focus({ preventScroll: true });
  }
};

$("#request-review").addEventListener("cancel", (event) => {
  if ($("#review-submit").disabled) event.preventDefault();
});

const MEMORY_LABELS = {
  office_address: "Office address",
  preferred_cab_provider: "Preferred cab vendor",
  preferred_meal_dietary: "Default dietary choice",
  preferred_meal_item: "Frequent meal item",
};

function renderMemories(memories) {
  const wrap = $("#memories-list");
  if (!wrap) return;
  const rows = Array.isArray(memories) ? memories : [];
  if (!rows.length) {
    wrap.replaceChildren(
      node(
        "span",
        "No learned memories cached yet. Confirm bookings or tell Silky your office address once to populate the cache.",
        "memory-empty",
      ),
    );
    return;
  }

  const chips = rows.map((mem) => {
    const chip = node("div", undefined, "memory-chip");
    const body = node("div", undefined, "memory-body");
    const label = MEMORY_LABELS[mem.memory_key] || mem.memory_key.replaceAll("_", " ");
    const score = Number(mem.reward_score || 0).toFixed(2);
    const hits = Number(mem.hit_count || 1);
    const source = mem.source ? String(mem.source).replaceAll("_", " ") : "voice";
    body.append(
      node("span", label, "memory-key"),
      node("span", String(mem.value || ""), "memory-val"),
      node("span", `Weight ${score} · ${hits}x · ${source}`, "memory-meta"),
    );

    const forgetBtn = node("button", "Forget", "memory-forget");
    forgetBtn.type = "button";
    forgetBtn.onclick = async () => {
      forgetBtn.disabled = true;
      try {
        const updated = await fetchJson("/api/dashboard/memories/delete", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ memory_key: mem.memory_key }),
        });
        applyOfficePayload(updated);
      } catch (err) {
        $("#office-feedback").textContent = err.message || "Could not remove memory.";
        $("#office-feedback").classList.add("error");
      } finally {
        forgetBtn.disabled = false;
      }
    };
    chip.append(body, forgetBtn);
    return chip;
  });
  wrap.replaceChildren(...chips);
}

function applyOfficePayload(cfg) {
  if (!cfg) return;
  const configured = Boolean(cfg.office_configured);
  $("#office-configured-pill").textContent = configured ? "Office details saved" : "Office setup needed";
  $("#office-configured-pill").className = "status-badge " + (configured ? "ok" : "warn");
  $("#office-name").value = cfg.office_name || "";
  $("#office-location").value = cfg.office_location || "";
  $("#office-phone").value = cfg.contact_phone || "";
  $("#office-approver").value = cfg.approver_name || "Demo coordinator";
  if (cfg.budget_caps) {
    $("#cap-cab").value = String(cfg.budget_caps.cab_inr || 1500);
    $("#cap-meal").value = String(cfg.budget_caps.meal_inr || 3000);
    $("#cap-per-head").value = String(cfg.budget_caps.per_head_inr || 350);
    $("#kpi-caps").textContent =
      `${money(cfg.budget_caps.cab_inr)} / ${money(cfg.budget_caps.meal_inr)}`;
    const officeTitle = !configured
      ? "Office setup needed"
      : cfg.office_name
        ? `${cfg.office_name} · ${cfg.office_location}`
        : cfg.office_location;
    $("#kpi-caps-note").textContent =
      `${money(cfg.budget_caps.per_head_inr)}/person meal cap · ${officeTitle}`;
  }
  renderMemories(cfg.memories);
}

async function loadOfficeConfig() {
  try {
    const cfg = await fetchJson("/api/dashboard/office");
    applyOfficePayload(cfg);
  } catch {
    /* Optional office panel sync. */
  }
}

async function loadWorkspaceMeta() {
  try {
    const ws = await fetchJson("/api/workspace");
    if (ws?.budget_caps) {
      $("#kpi-caps").textContent =
        `${money(ws.budget_caps.cab_inr)} / ${money(ws.budget_caps.meal_inr)}`;
      const officeTitle =
        ws.office_configured === false
          ? "Office setup needed"
          : ws.office_name
            ? `${ws.office_name} · ${ws.office_location}`
            : ws.office_location;
      $("#kpi-caps-note").textContent =
        `${money(ws.budget_caps.per_head_inr)}/person meal cap · ${officeTitle}`;
    }
  } catch {
    /* Non-fatal metadata fetch. */
  }
}

async function loadDashboard({ office = true } = {}) {
  clearTimeout(orderRefreshTimer);
  $("#refresh-btn").disabled = true;
  try {
    const [data] = await Promise.all([
      fetchJson("/api/dashboard/orders"),
      office ? loadOfficeConfig() : null,
    ]);
    allOrders = Array.isArray(data.orders) ? data.orders : [];
    openRequests = Array.isArray(data.open_requests) ? data.open_requests : [];
    const wasHidden = $("#office-settings").getClientRects().length === 0;
    showDashboard();
    if (wasHidden && location.hash === "#office-settings") $("#office-settings").scrollIntoView();
    renderKpis();
    renderOrdersTable();
    renderOpenRequests();
    if (openRequests.some((item) => item.state === "EXECUTING")) {
      orderRefreshTimer = setTimeout(() => loadDashboard({ office: false }), 1200);
    }
    $("#last-updated").textContent =
      "Updated " +
      new Intl.DateTimeFormat("en-IN", { timeStyle: "medium", timeZone: "Asia/Kolkata" }).format(
        new Date(),
      );
  } catch (error) {
    if (error.status === 401) showAuth();
    else showAuth(error.message);
  } finally {
    $("#refresh-btn").disabled = false;
  }
}

$("#login-form").onsubmit = async (event) => {
  event.preventDefault();
  const password = $("#password").value;
  if (!password) return;
  $("#login-btn").disabled = true;
  $("#auth-error").hidden = true;
  try {
    await fetchJson("/api/dashboard/login", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ password }),
    });
    $("#password").value = "";
    await Promise.all([loadWorkspaceMeta(), loadDashboard()]);
  } catch (error) {
    const errBox = $("#auth-error");
    errBox.textContent = error.message;
    errBox.hidden = false;
  } finally {
    $("#login-btn").disabled = false;
  }
};

$("#office-form").onsubmit = async (event) => {
  event.preventDefault();
  const btn = $("#office-save-btn");
  const feedback = $("#office-feedback");
  btn.disabled = true;
  feedback.textContent = "";
  feedback.classList.remove("error");
  try {
    const saved = await fetchJson("/api/dashboard/office", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        office_name: $("#office-name").value.trim(),
        office_location: $("#office-location").value.trim(),
        contact_phone: $("#office-phone").value.trim(),
        approver_name: $("#office-approver").value.trim() || "Demo coordinator",
        cab_inr: Number($("#cap-cab").value),
        meal_inr: Number($("#cap-meal").value),
        per_head_inr: Number($("#cap-per-head").value),
      }),
    });
    applyOfficePayload(saved);
    feedback.textContent = "Saved! All new cab rides and meal deliveries will use these office details.";
  } catch (error) {
    feedback.textContent = error.message || "Could not save office settings.";
    feedback.classList.add("error");
  } finally {
    btn.disabled = false;
  }
};

$("#toggle-pw").onclick = () => {
  const input = $("#password");
  const isHidden = input.type === "password";
  input.type = isHidden ? "text" : "password";
  $("#toggle-pw").textContent = isHidden ? "Hide" : "Show";
};

$("#refresh-btn").onclick = () => loadDashboard();

$("#logout-btn").onclick = async () => {
  await fetchJson("/api/dashboard/logout", { method: "POST" }).catch(() => {});
  allOrders = [];
  openRequests = [];
  showAuth();
};

for (const btn of all("[data-cat]")) {
  btn.onclick = () => {
    activeCategory = btn.dataset.cat;
    for (const other of all("[data-cat]")) {
      other.classList.toggle("active", other === btn);
    }
    renderOrdersTable();
  };
}

$("#search-orders").oninput = (event) => {
  searchQuery = event.target.value;
  renderOrdersTable();
};

loadWorkspaceMeta();
loadDashboard();
