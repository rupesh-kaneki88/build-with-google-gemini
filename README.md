# Silky

*A smooth operator for the office.*

Team **a-bit** is building Silky for **Build with Google Gemini**, PS 02 — Voice-Driven Agentic Workflow Automation.

An office coordinator arranging an airport pickup and a team lunch has to collect two quotes, check the budget and enter both expenses. Silky is designed to handle that workflow in English or Hinglish while leaving the spending decision with the coordinator.

## A sample booking

> **Coordinator** — “Koramangala se airport ke liye 6 baje cab book karo, aur office ke liye eight veg thalis. Lunch ka budget ₹2,400 hai.”
>
> **Silky** — “Cab ₹420 hai aur eight thalis ₹2,160. Total ₹2,580. Dono book kar doon?”
>
> **Coordinator** — “Haan, kar do.”

The ₹2,400 limit applies to lunch. Both quotes stay pending while the coordinator hears the full ₹2,580 total. After spoken approval, the expected ledger contains two receipts.

| Sample receipt | Expense | Amount |
| --- | --- | ---: |
| CAB-882 | Koramangala to Bengaluru airport | ₹420 |
| FOD-419 | Eight veg thalis delivered to the office | ₹2,160 |

## When a quote exceeds policy

The sample office policy caps a team meal at ₹3,000 and ₹350 per person. A ₹4,500 biryani order for ten exceeds both limits. Silky should explain why, offer a ₹2,700 combo at ₹270 per person, and read back the revised price. Choosing the combo requests a new quote. Booking it requires fresh spoken approval.

## Run the workspace

From the repository root, use Python 3.11 to start the web console and API together.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Open the [voice agent](http://127.0.0.1:8000/) and tap the microphone. Speak a request in English or Hinglish. Scroll down to choose an example or type a request. When the agent needs more information, answer in the same conversation. **Stop agent** ends listening and silences replies.

Typed requests, policy checks, and quick quotes run locally. For spoken requests and replies, configure the Vertex project and credentials, open the workspace on localhost or HTTPS, and allow microphone access. Listen through the full quote and say “Confirm” or “Haan kar do”. You can select **Hear quote** to replay it. Bookings use sandbox vendors. [Backend setup and Vertex configuration](backend/README.md)

The [coordinator dashboard](http://127.0.0.1:8000/dashboard/) lists orders and open requests across sessions. Set a private `DASHBOARD_PASSWORD` in `.env` to enable sign-in.

## Preview the receipt states

Open the [fixture preview](http://127.0.0.1:8000/receipt-preview.html) while the service is running. Select a scenario to inspect quoted, over-budget, revised, and booked states. The preview also runs independently using `python3 -m http.server 8080 --bind 127.0.0.1 --directory frontend` and the [standalone preview URL](http://127.0.0.1:8080/receipt-preview.html).

| Path | Purpose |
| --- | --- |
| [frontend/index.html](frontend/index.html) | Accessible single-page operations workspace. |
| [frontend/app.js](frontend/app.js) | Session, voice, readback, and approval interactions. |
| [frontend/receipt-panel.js](frontend/receipt-panel.js) | Shared request summary and expense ledger. |
| [backend/](backend/README.md) | FastAPI service, policy checks, and sandbox tools. |
