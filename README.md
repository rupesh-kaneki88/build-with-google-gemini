# Silky

*A smooth operator for the office.*

Team **a-bit** is building Silky for **Build with Google Gemini**, PS 02 — Voice-Driven Agentic Workflow Automation.

An office coordinator arranging an airport pickup and a team lunch has to collect quotes, check policy and user budgets, review costs, and record receipts. Silky handles that workflow aloud in Indian English or Hinglish over direct APIs while leaving every spend approval explicitly with the coordinator.

## Try the prototype

- [Voice workspace](https://silky-93661409507.asia-southeast1.run.app/) opens directly in your browser.
- [Coordinator dashboard](https://silky-93661409507.asia-southeast1.run.app/dashboard/) accepts the demo password `Gks_m3VqXzYaJ7ssmWx1sZNKCQpmKl40`.
- [Sample quote and receipt screens](https://silky-93661409507.asia-southeast1.run.app/receipt-preview.html) show the workflow with demo data.

## A sample booking

> **Coordinator** — “Koramangala se airport ke liye 6 baje cab book karo, aur office ke liye eight veg thalis. Lunch ka budget ₹2,400 hai.”
>
> **Silky** — “Cab ₹420 hai aur eight thalis ₹2,160. Total ₹2,580. Dono book kar doon?” *(With `LIVE_ROUTES_ENABLED=true`, the cab quote uses live road distance and Uber/Ola/Rapido rate cards instead of the flat ₹420 sandbox fare.)*
>
> **Coordinator** — “Haan, kar do.”

The ₹2,400 limit applies to lunch. Both quotes stay pending while the coordinator hears the full total aloud. After post-readback spoken approval, a background worker finalizes the receipts and mirrors them to Google Sheets.

| Sample receipt | Expense | Amount |
| --- | --- | ---: |
| CAB-882 | Koramangala to Bengaluru airport | ₹420 |
| FOD-419 | Eight veg thalis delivered to the office | ₹2,160 |

## When a quote exceeds policy

The sample office policy caps a cab ride at **₹1,500** (`C1`), a team meal order at **₹3,000** (`M1`), and per-person food spend at **₹350** (`M2`). A ₹4,500 biryani order for ten exceeds both food limits (`10 × ₹450`). Silky explains the breach, offers a compliant ₹2,700 `Office Combo` alternative at ₹270 per person, and requires fresh readback and spoken approval before placing the revised quote.

---

## How prices, routes & vendors are fetched

Silky separates **real external lookups** from **deterministic demo catalogs** so pricing is predictable offline and realistic online:

### 1. Cab routing & fares ([routing_tool.py](backend/tools/routing_tool.py), [mobility_tool.py](backend/tools/mobility_tool.py))

* **With `LIVE_ROUTES_ENABLED=true` (real road distance + Uber / Ola / Rapido pricing):**
  1. **Route & GPS lookup:** Calls **Google Maps Routes API v2** (`routes.googleapis.com` when `GOOGLE_MAPS_API_KEY` is configured or enabled on `GCP_PROJECT_ID`), automatically falling back to **OpenStreetMap Nominatim** (geocoding) + **OSRM** (`router.project-osrm.org` driving route) with Bengaluru office/airport aliases (`Office`, `BLR Airport`, `Koramangala`, etc.) and an in-memory LRU route cache.
  2. **Fare calculation:** Applies a transparent local **rate card (`base + km × rate + min × rate`)** across **Uber**, **Ola**, and **Rapido**, defaults unbranded requests to **Uber**, lets you switch providers by voice (*"Use Ola"*, *"Switch to Rapido"*) or UI pills, and shows side-by-side price comparisons.
  3. **Uber app handoff:** Generates a live **Uber Universal Deep Link** (`https://m.uber.com/ul/?action=setPickup...`) pre-filled with the resolved pickup and drop-off GPS coordinates so clicking **Book in Uber** / **Open in Uber** launches Uber ready to request.
  4. **Dispatch:** Confirming inside Silky logs a deterministic sandbox receipt ID (`CAB-<sha256>`) rather than charging a live Uber/Ola/Rapido partner billing account.

| Provider | Tier / Product | Base (₹) | Per km (₹) | Per min (₹) | Min fare (₹) |
| --- | --- | ---: | ---: | ---: | ---: |
| **Uber** | Uber Go *(Mini)* | 80 | 17.5 | 1.8 | 165 |
| **Uber** | Uber Premier *(Sedan)* | 95 | 19.5 | 2.0 | 205 |
| **Uber** | Uber XL *(SUV)* | 150 | 26.0 | 2.5 | 290 |
| **Uber** | Uber Auto | 40 | 13.5 | 1.1 | 65 |
| **Ola** | Ola Mini | 72 | 16.5 | 1.6 | 155 |
| **Ola** | Ola Prime Sedan | 90 | 19.0 | 2.0 | 195 |
| **Ola** | Ola Prime SUV | 140 | 25.0 | 2.5 | 270 |
| **Ola** | Ola Auto | 38 | 13.0 | 1.0 | 60 |
| **Rapido** | Rapido Cab *(Mini / Sedan)* | 65 / 78 | 15.5 / 17.5 | 1.5 / 1.7 | 140 / 170 |
| **Rapido** | Rapido Auto | 32 | 12.5 | 1.0 | 55 |
| **Rapido** | Rapido Bike | 25 | 8.0 | 0.8 | 45 |

* **With `LIVE_ROUTES_ENABLED=false` (offline / automated test mode):**
  * Uses deterministic flat sandbox fares under **`Demo City Cabs`** (`6` min ETA): **Mini ₹360**, **Prime Sedan ₹420**, **Prime SUV ₹650**.

### 2. Team meals ([ondc_food_tool.py](backend/tools/ondc_food_tool.py))

* Food quotes come from a deterministic demo menu under **`Demo Office Kitchen`** (`28` min ETA, with 5% inclusive GST breakdown calculated for policy/metrics):

| Menu Item | Query Match Examples | Price / person (₹) | Policy Fit (`M2` ₹350/head) |
| --- | --- | ---: | --- |
| **Veg / Non-Veg Executive Thali** | `thali`, `lunch`, `meal`, `dinner` | ₹270 | Compliant |
| **Office Combo** *(fallback offer)* | `combo`, `office combo` | ₹270 | Compliant |
| **Veg / Non-Veg Snack Box** | `snack`, `samosa`, `chai`, `coffee` | ₹90 | Compliant |
| **Premium Biryani Feast** | `biryani`, `feast`, `premium` | ₹450 | Triggers `M2` (& `M1` above ₹3,000) |

* Confirmed meal orders receive a deterministic idempotent receipt ID (`FOD-<sha256>`), preventing duplicate charges or double ledger writes across retries.

---

## Voice architecture, guardrails & data storage

### Voice & conversation pipeline
* **Speech recognition & agent tool calling:** Regional Vertex AI **Gemini Live** (`gemini-3.8-live` in `asia-south1`) with `en-IN` and `hi-IN` transcription, plus deterministic local fallback parsing supporting mid-sentence self-corrections (*"order 8 thalis, actually 6"*, *"at 4 PM, actually 6"*).
* **Indian TTS playback & caching:** Vertex **Gemini TTS** (`gemini-3.8-flash-lite-tts` with Indian concierge voice `en-in-concierge-3` and `en-IN` / `hi-IN` language config), cached in server and browser RAM for instant quote replays.
* **UI controls:** Configurable **Voice threshold** noise gate (`#noise-threshold`) to ignore steady room/store noise, **Hands-free conversation**, and **Auto voice approval** (default ON to open the mic smoothly after readback; when OFF, asks if you want changes first).
* **Per-task cost metrics:** Every quoted/booked task displays cap utilization `%`, `₹/head` or `₹/km`, GST breakdown, and turnaround latency (`latency_ms`).

### Guardrails
* **Spend policy (`BudgetCaps` + [`evaluate_policy`](backend/policy_engine.py#L283-L423)):** Integer-paise checks block bookings above `C1` (₹1,500 cab), `M1` (₹3,000 meal), `M2` (₹350/person), or user limits (`U1`).
* **Spoken confirmation proof ([`_authorize_confirmation_locked`](backend/policy_engine.py#L1279-L1339)):** Typed text can never confirm bookings. Execution only proceeds after `/readback-started` → full spoken readback → `/readback-finished` → a freshly captured post-readback spoken `"Confirm"` / `"Yes"` / `"Haan kar do"`.
* **Off-topic / nonsense guard:** Friendly greetings and small talk are answered naturally without penalty; non-booking/off-topic requests receive one warning, then close the session cleanly if repeated.

### Where data is stored

| Store | Purpose | Persistence |
| --- | --- | --- |
| [`.silky_sessions.json`](backend/config.py#L58) | Coordinator sessions, pending quotes, readback arms, and booking recovery state | Local atomic JSON |
| [`expenses.json`](backend/config.py#L57) | Immutable local receipt ledger (`order_id`, vendor, amount, GST status, approver, IST timestamp) | Local atomic JSON |
| **Google Sheets (`SHEET_ID`)** | Optional live mirror appended to Sheet 1 with automatic column headers (`Timestamp` … `Approved By`) | Real Google Sheets API (`gspread`) |

---

## Run the workspace

From the repository root, use Python 3.11 to start the web console and API together:

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Open the [voice agent](http://127.0.0.1:8000/) and tap the microphone. Speak a request in English or Hinglish, scroll down to choose a quick suggestion or type, adjust **Voice threshold** in noisy environments, and listen through the readback before saying `"Confirm"` or `"Haan kar do"`. Select **Hear quote** / **Replay quote** to replay readback aloud, or click **Stop agent** to silence replies. [Backend setup and Vertex configuration](backend/README.md)

The [coordinator dashboard](http://127.0.0.1:8000/dashboard/) shows total spend, average cost, per-order cap %, confirmed receipts, and open sessions across restarts. Set `DASHBOARD_PASSWORD` in `.env` to enable sign-in.

Save the office pickup and delivery address and contact phone in the [Coordinator Dashboard](http://127.0.0.1:8000/dashboard/#office-settings). If a request is waiting on office setup, return to the voice agent and select **Resume request**.

In the Coordinator Dashboard, **Open & pending requests** lets a signed-in coordinator review and approve an itemized quote or reject it with an optional reason. Dashboard approvals launch the same sandbox booking worker. Voice approvals still require the spoken price readback and confirmation.

## Preview the receipt states

Open the [fixture preview](http://127.0.0.1:8000/receipt-preview.html) while the service is running to inspect quoted, over-budget, revised, and booked scenarios. The preview also runs standalone via `python3 -m http.server 8080 --bind 127.0.0.1 --directory frontend` at [the standalone preview URL](http://127.0.0.1:8080/receipt-preview.html).

| Path | Purpose |
| --- | --- |
| [frontend/index.html](frontend/index.html) | Single-page voice workspace, controls, and quick suggestions. |
| [frontend/app.js](frontend/app.js) | Session lifecycle, WebSocket/WAV voice flow, readback, and approval playback. |
| [frontend/live-voice.js](frontend/live-voice.js) | Persistent push-to-talk WebSocket client to Gemini Live. |
| [frontend/microphone.js](frontend/microphone.js) | PCM16 recorder and configurable noise-gate endpoint detector. |
| [frontend/receipt-panel.js](frontend/receipt-panel.js) | Quote card, Uber/Ola/Rapido provider pills, per-task cost metrics, and ledger table. |
| [frontend/dashboard/](frontend/dashboard/index.html) | Coordinator overview across confirmed receipts and pending sessions. |
| [backend/](backend/README.md) | FastAPI service, Vertex AI Live & TTS integration, routing, policy checks, and ledger tools. |

## Host the demo

[Deploy Silky on Cloud Run with Firestore recovery](backend/DEPLOY.md).
