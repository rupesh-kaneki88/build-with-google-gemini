import { node, icon, emptyState, money } from "./ui.js";

export const stateLabels = {
  IDLE: "Idle",
  NEEDS_CLARIFICATION: "Details needed",
  POLICY_WARNING: "Over policy",
  AWAITING_CONFIRMATION: "Awaiting approval",
  EXECUTING: "Booking",
  COMPLETED: "Completed",
  PARTIAL: "Partially complete",
  CANCELLED: "Cancelled",
};

function receiptDetail(receipt) {
  const details = node("details", undefined, "receipt-details");
  const summary = node("summary");
  const id = node("span", receipt.order_id, "receipt-id");
  summary.setAttribute("aria-label", "Receipt " + receipt.order_id);
  summary.append(id);
  details.append(summary);
  const date = new Date(receipt.timestamp);
  const info = node("div", undefined, "receipt-meta");
  info.append(node("code", receipt.order_id), node("span", "Approved by " + receipt.approved_by));
  if (Number.isFinite(date.valueOf())) {
    const time = node(
      "time",
      new Intl.DateTimeFormat("en-IN", {
        dateStyle: "medium",
        timeStyle: "short",
        timeZone: "Asia/Kolkata",
      }).format(date) + " IST",
    );
    time.dateTime = receipt.timestamp;
    info.append(time);
  }
  details.append(info);
  return details;
}

function ledger(rows) {
  const scroll = node("div", undefined, "table-scroll");
  scroll.tabIndex = 0;
  scroll.setAttribute("role", "region");
  scroll.setAttribute("aria-label", "Session expenses");
  const table = node("table");
  table.setAttribute("aria-label", "Sandbox expense ledger");
  const head = table.createTHead().insertRow();
  for (const label of ["Receipt ID", "Category", "Vendor", "Amount", "GST status"]) {
    const th = node("th", label);
    th.scope = "col";
    head.append(th);
  }
  const body = table.createTBody();
  for (const receipt of rows) {
    const row = body.insertRow();
    row.insertCell().append(receiptDetail(receipt));
    row.insertCell().textContent = receipt.category;
    row.insertCell().textContent = receipt.vendor;
    row.insertCell().textContent = money(receipt.amount_inr);
    row.insertCell().append(node("span", receipt.gst_status, "verified"));
  }
  scroll.append(table);
  if (!rows.length) {
    const blank = node("div", undefined, "ledger-empty");
    blank.append(icon("ledger"), node("span", "Approved expenses will appear here."));
    scroll.append(blank);
  }
  return scroll;
}

function taskRow(task) {
  const row = node("div", undefined, "task");
  const cab = task.category === "cab";
  const badge = node("span", undefined, "tile " + (cab ? "teal" : "amber"));
  badge.append(icon(cab ? "car" : "meal"));
  const info = node("div", undefined, "task-info");
  info.append(node("strong", task.vendor), node("small", task.summary));
  if (task.receipt_id) info.append(node("code", task.receipt_id, "task-receipt"));
  const cost = node("div", undefined, "task-cost");
  cost.append(node("strong", money(task.amount_inr)), node("small", task.status.toLowerCase()));
  row.append(badge, info, cost);
  return row;
}

// The standalone fixture preview and the operational console share this renderer.
export function renderReceiptPanel(snapshot) {
  const panel = document.querySelector("#receipt-panel");
  const expenses = document.querySelector("#expense-rows");
  const parts = [];
  if (!expenses)
    parts.push(node("h2", stateLabels[snapshot.state] || snapshot.state), node("p", snapshot.message));
  if (!snapshot.tasks.length)
    parts.push(emptyState("list", "No active quote", "Quoted items and totals will appear here."));
  else {
    parts.push(...snapshot.tasks.map(taskRow));
    const total = node("div", undefined, "total");
    total.append(node("span", "Request total"), node("strong", money(snapshot.total_inr)));
    parts.push(total);
  }
  if (snapshot.policy_breaches?.length) {
    const list = node("ul", undefined, "breaches");
    for (const breach of snapshot.policy_breaches) list.append(node("li", breach.detail));
    parts.push(list);
  }
  if (snapshot.sheet_sync_error)
    parts.push(node("p", "Local receipts saved. Sheets sync needs attention.", "sheet-error"));
  const rows = ledger(snapshot.expenses);
  if (expenses) expenses.replaceChildren(rows);
  else parts.push(node("h3", "Sandbox expense ledger"), rows);
  panel.replaceChildren(...parts);
}
