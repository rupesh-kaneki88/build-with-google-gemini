# SpeakOnce

Team **a-bit** is building SpeakOnce for **Build with Google Gemini**, PS 02 — Voice-Driven Agentic Workflow Automation.

An office coordinator arranging an airport pickup and a team lunch has to collect two quotes, check the budget and enter both expenses. SpeakOnce is designed to handle that workflow in English or Hinglish while leaving the spending decision with the coordinator.

## A sample booking

> **Coordinator** — “Koramangala se airport ke liye 6 baje cab book karo, aur office ke liye eight veg thalis. Lunch ka budget ₹2,400 hai.”
>
> **SpeakOnce** — “Cab ₹420 hai aur eight thalis ₹2,160. Total ₹2,580. Dono book kar doon?”
>
> **Coordinator** — “Haan, kar do.”

The ₹2,400 limit applies to lunch. Both quotes stay pending while the coordinator hears the full ₹2,580 total. After spoken approval, the expected ledger contains two receipts.

| Sample receipt | Expense | Amount |
| --- | --- | ---: |
| CAB-882 | Koramangala to Bengaluru airport | ₹420 |
| FOD-419 | Eight veg thalis delivered to the office | ₹2,160 |

## When a quote exceeds policy

The sample office policy caps a team meal at ₹3,000 and ₹350 per person. A ₹4,500 biryani order for ten exceeds both limits. SpeakOnce should explain why, offer a ₹2,700 combo at ₹270 per person, and read back the revised price. Choosing the combo requests a new quote. Booking it requires fresh spoken approval.

## Prototype status

The project is in development. The planned voice console uses Gemini Live on Vertex AI to interpret requests. A Python backend obtains cab and food quotes in parallel, checks spending limits and records each confirmed receipt in a local ledger.

The dialogue, prices and receipt IDs above are illustrative sandbox data.

## Run the receipt preview

From the repository root, serve the frontend with Python 3.

```sh
python3 -m http.server 8080 --bind 127.0.0.1 --directory frontend
```

Open [the local receipt preview](http://127.0.0.1:8080/receipt-preview.html). Choose a scenario to see its state and message. Expand **View sample JSON** to compare the empty expense list in “happy quote” with the two receipts in “happy booked”. The preview uses local sample data and runs independently of the voice service.

| Path | Purpose |
| --- | --- |
| [frontend/receipt-panel.js](frontend/receipt-panel.js) | Start here to build the task cards and ledger in `renderReceiptPanel(snapshot)`. |
| [frontend/receipt-panel.css](frontend/receipt-panel.css) | Style the cards, totals and ledger inside `#receipt-panel`. |
| [frontend/receipt-preview.html](frontend/receipt-preview.html) | Run the panel against the five bundled scenarios. |
| [backend/](backend/README.md) | Python package layout for voice, policy and sandbox tools. |
