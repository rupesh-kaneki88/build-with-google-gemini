// The preview and the voice console use the same render function.
export function renderReceiptPanel(snapshot) {
  const panel = document.querySelector("#receipt-panel");
  const state = document.createElement("h2");
  state.textContent = snapshot.state.replaceAll("_", " ").toLowerCase();

  const message = document.createElement("p");
  message.textContent = snapshot.message;
  panel.replaceChildren(state, message);

  // Render a quote card per snapshot.tasks entry and display snapshot.total_inr.
  // Render the ledger from snapshot.expenses, including its empty state.
}
