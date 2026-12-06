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
    const err = new Error(
      typeof payload.detail === "string" ? payload.detail : "Request failed.",
    );
    err.status = response.status;
    throw err;
  }
  return payload;
}

function renderKpis() {
  const totalSpend = allOrders.reduce((acc, row) => acc + (Number(row.amount_inr) || 0), 0);
  const cabCount = allOrders.filter((row) => row.category === "cab").length;
  const foodCount = allOrders.filter((row) => row.category === "food").length;

  $("#kpi-spend").textContent = money(totalSpend);
  $("#kpi-orders").textContent = String(allOrders.length);
  $("#kpi-split").textContent = `${cabCount} cab · ${foodCount} food`;
  $("#kpi-open").textContent = String(openRequests.length);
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
        allOrders.length
          ? "No orders match the current filter."
          : "No confirmed bookings recorded yet.",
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

    const amountCell = tr.insertCell();
    amountCell.className = "num";
    amountCell.textContent = money(row.amount_inr || 0);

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
        chips.append(
          node("span", `${t.category.toUpperCase()} · ${t.summary} (${money(t.amount_inr)})`, "task-chip"),
        );
      }
      card.append(chips);
    }
    return card;
  });

  list.replaceChildren(...cards);
}

async function loadWorkspaceMeta() {
  try {
    const ws = await fetchJson("/api/workspace");
    if (ws?.budget_caps) {
      $("#kpi-caps").textContent = `${money(ws.budget_caps.cab_inr)} / ${money(ws.budget_caps.meal_inr)}`;
      $("#kpi-caps-note").textContent = `${money(ws.budget_caps.per_head_inr)}/person meal cap · ${ws.office_location}`;
    }
  } catch {
    /* Non-fatal metadata fetch. */
  }
}

async function loadDashboard() {
  $("#refresh-btn").disabled = true;
  try {
    const data = await fetchJson("/api/dashboard/orders");
    allOrders = Array.isArray(data.orders) ? data.orders : [];
    openRequests = Array.isArray(data.open_requests) ? data.open_requests : [];
    showDashboard();
    renderKpis();
    renderOrdersTable();
    renderOpenRequests();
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
