# SpeakOnce backend

The planned FastAPI service owns the voice session, spend checks and confirmed bookings. The frontend receipt preview runs independently using sample responses.

| Planned module | Responsibility |
| --- | --- |
| `main.py` | Serve the HTTP and WebSocket entry points and deliver receipt-panel updates. |
| `orchestrator.py` | Route Gemini Live requests to the cab and meal quote functions. |
| `policy_engine.py` | Check the applicable caps and bind spoken approval to the current quote. |
| `tools/mobility_tool.py` | Quote and book a sandbox cab. |
| `tools/ondc_food_tool.py` | Quote and place a sandbox food order. |
| `tools/ledger_tool.py` | Record a row for each confirmed vendor receipt. |

The JSON examples show the response shape shared by the backend and the receipt panel. [Sample responses](../frontend/fixtures/dashboard-fixtures.json)
