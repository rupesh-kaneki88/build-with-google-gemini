# Silky backend

## Run locally

From the repository root, create the environment using Python 3.11.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

Run `curl http://127.0.0.1:8000/api/health` in a second terminal. With the default settings the response is `{"status":"ok","vertex_project_configured":false}`. The flag reports whether a project ID was supplied. API startup and health checks work offline. The interactive API reference is available at [local API docs](http://127.0.0.1:8000/docs).

Open [the operations workspace](http://127.0.0.1:8000/) to use the console and API on the same origin. The standalone receipt preview reads its bundled JSON. Bind the service to loopback for the demo.

## Configure the service

The service reads the repository's `.env` on startup. Copy [.env.example](../.env.example) to `.env` for local overrides. Shell variables take precedence. Restart the server after changing settings.

| Setting | Purpose |
| --- | --- |
| `GCP_PROJECT_ID` | Team's credited project for Vertex calls. Optional for local startup. |
| `GCP_LOCATION` | Vertex region. Defaults to `asia-south1` and also accepts `us-central1`. |
| `LIVE_MODEL` | Regional Live model ID, initially `gemini-3.8-live`. |
| `BUDGET_CAPS` | JSON object with positive whole-rupee limits. Defaults are ₹1,500 per cab, ₹3,000 per meal order and ₹350 per person. |
| `SHEET_ID` | Optional spreadsheet ID for mirroring confirmed expenses to the first tab. |

### Enable the Sheets receipt mirror

Enable the Google Sheets API and IAM Service Account Credentials API in the Cloud project. Give the service account **Editor** access to the spreadsheet. For keyless local development, grant the user signed in through `gcloud auth application-default login` the **Service Account Token Creator** role on that service account. Set `SHEET_ID` and `SHEETS_SERVICE_ACCOUNT_EMAIL` in `.env`. The backend uses local Application Default Credentials to request a short-lived Sheets token.

For key-based setups, leave `SHEETS_SERVICE_ACCOUNT_EMAIL` empty and place the key at `~/.config/gspread/service_account.json`, or set `GOOGLE_APPLICATION_CREDENTIALS` to its absolute path. Restart the backend after changing `.env`. The mirror adds each confirmed receipt to the first tab.

## Quote and approve

Send a preset to `POST /api/voice-command` with a JSON body such as `{"text":"Order veg lunch for eight"}`. The snapshot contains the session ID, quote version, task prices and expense rows. In `NEEDS_CLARIFICATION`, send the reply with the same session ID. A reply such as “eight” completes a headcount question.

Play the full price readback for the current quote. After playback finishes, send `readback_finished` over `/ws/voice` or post `{"quote_version":1}` to `/api/sessions/{session_id}/readback-finished`, substituting the actual version. Then capture the coordinator's next spoken turn.

- **WebSocket microphone** — For a push-to-talk button, open `/ws/voice?push_to_talk=true`. Stream mono PCM16 at 16 kHz. Send `{"type":"audio_end"}` when the push-to-talk button is released. Wait for the coordinator transcript before starting the next turn. This boundary identifies separate recordings when Vertex omits audio offsets. The backend checks the server-observed start of the audio against the current playback acknowledgement when Vertex returns the input transcript.
- **WAV microphone** — At push-to-talk, post to `/api/sessions/{session_id}/audio-start` and wait for its `capture_id` before recording. Upload a mono PCM16 WAV at 16 kHz to `POST /api/voice-command` as multipart fields `audio`, `session_id` and `capture_id`. Each ID is single-use. An ordinary upload can request a quote. Checkout requires a matching capture and an explicit approval transcribed by Vertex.
- **Offline** — Typed text and an optional WAV `transcript_hint` can exercise quoting and clarification. Checkout becomes available with a Vertex voice connection.

The local prototype uses one API worker. Before vendor dispatch it journals the approved quote and turn ID. It saves the returned receipts before writing the expense rows. On restart it resumes interrupted approvals with the same vendor keys. For a `PARTIAL` snapshot, retry the original approval through `POST /api/confirm/{session_id}` with `quote_version` and the snapshot's `retry_approval_turn_id` as `approval_turn_id`. A changed pending item needs a new readback and approval. Previously booked items keep their receipts.

## Check Vertex Live access

Select the hackathon project with billing and the Vertex AI API enabled. The caller needs model invocation access, typically the Vertex AI User role. With the Google Cloud CLI installed, an active virtual environment and your real project ID substituted below, run:

```sh
export GCP_PROJECT_ID='your-credited-project-id'
gcloud auth application-default login
gcloud auth application-default set-quota-project "$GCP_PROJECT_ID"
python -m backend.vertex_check
```

This command opens one billable regional Live session using Application Default Credentials, sends a short text greeting and waits up to 30 seconds for an audio frame. A successful check prints the byte count, model and region and exits zero. For a permission error, check the project, identity and API enablement. For a model availability error, check the regional model card. [Live session guide](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/live-api/start-manage-session) · [Regional model availability](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/gemini/3-8-live)

## Backend layout

| Module | Responsibility |
| --- | --- |
| `main.py` | FastAPI startup, checkout recovery, HTTP and WebSocket endpoints. |
| `config.py` | Shared, validated settings for the service and connection check. |
| `vertex_check.py` | On-demand Vertex Live connectivity check. |
| `orchestrator.py` | Route voice requests to the quote tools and accept Vertex transcripts. |
| `policy_engine.py` | Check spend caps, bind approval to the quote and journal booking progress. |
| `tools/` | Sandbox cab and meal vendors, local expense ledger and optional Sheets mirror. |

Run the local regression suite from the repository root with `python -m unittest discover -s tests`. It uses temporary ledgers and simulated Vertex events.

The JSON examples show the response shape shared by the backend and the receipt panel. [Sample responses](../frontend/fixtures/dashboard-fixtures.json)
