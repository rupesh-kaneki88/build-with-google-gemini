"""Comprehensive unit and integration tests for the SpeakOnce backend."""

import asyncio
import io
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch
import wave

from fastapi.testclient import TestClient
from google.genai import types

from backend.config import BudgetCaps, Settings
from backend.genai_client import build_genai_client
from backend.main import create_app
from backend.orchestrator import parse_user_utterance
from backend.policy_engine import (
    ApprovalConflictError,
    BudgetConstraint,
    CabQuote,
    FoodQuote,
    SessionManager,
    evaluate_policy,
)
from backend.tools.ledger_tool import get_all_expenses
from backend.tools.mobility_tool import book_cab, get_cab_quote
from backend.tools.ondc_food_tool import get_food_quote, place_food_order


def make_pcm16_16k_wav(*, channels: int = 1, rate: int = 16000, frames: int = 1600) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(b"\x01\x00" * frames * channels)
    return buf.getvalue()


class TestConfigAndClient(unittest.TestCase):
    def test_settings_accepts_global_and_multi_regions(self) -> None:
        for loc in ("asia-south1", "us-central1", "global", "us", "eu"):
            s = Settings(_env_file=None, gcp_location=loc, gcp_project_id="proj-1")
            self.assertEqual(s.gcp_location, loc)

    def test_only_the_credited_vertex_project_can_be_used(self) -> None:
        with patch.dict("os.environ", {"USE_VERTEXAI": "false", "GEMINI_API_KEY": "unused"}):
            with patch("backend.genai_client.genai.Client") as factory:
                missing = Settings(_env_file=None, gcp_project_id="")
                self.assertIsNotNone(missing.cloud_ready_reason)
                with self.assertRaises(ValueError):
                    build_genai_client(missing)
                factory.assert_not_called()
                build_genai_client(Settings(_env_file=None, gcp_project_id="demo"))
                self.assertIs(factory.call_args.kwargs["vertexai"], True)
                self.assertEqual(factory.call_args.kwargs["project"], "demo")
                self.assertNotIn("api_key", factory.call_args.kwargs)


class TestToolsAndPolicy(unittest.IsolatedAsyncioTestCase):
    async def test_parallel_quotes_overlap_and_match_fixture_prices(self) -> None:
        start = time.perf_counter()
        cab, food = await asyncio.gather(
            get_cab_quote("Koramangala", "BLR Airport", "6 PM IST"),
            get_food_quote("Veg Executive Thali", 8),
        )
        elapsed = time.perf_counter() - start
        self.assertLess(elapsed, 0.55)
        self.assertEqual(cab["fare_inr"], 420)
        self.assertEqual(cab["eta_mins"], 6)
        self.assertEqual(cab["status"], "QUOTED")
        self.assertIsNone(cab["booking_id"])
        self.assertEqual(food["total_inr"], 2160)
        self.assertEqual(food["gst_inr"], 108)
        self.assertEqual(food["eta_mins"], 28)
        self.assertEqual(food["status"], "QUOTED")
        self.assertIsNone(food["order_id"])

    async def test_idempotent_booking_and_zero_headcount_rejected(self) -> None:
        with self.assertRaises(ValueError):
            await get_food_quote("Veg Thali", 0, delay_seconds=0)

        cab_q = await get_cab_quote("Office", "Indiranagar", "4 PM IST", delay_seconds=0)
        b1 = await book_cab(cab_q, "sess-1:v1:cab", delay_seconds=0)
        b2 = await book_cab(b1, "sess-1:v1:cab", delay_seconds=0)
        self.assertEqual(b1["booking_id"], b2["booking_id"])
        self.assertEqual(b2["status"], "BOOKED")

    def test_cap_boundaries_in_paise(self) -> None:
        caps = BudgetCaps(cab_inr=1500, meal_inr=3000, per_head_inr=350)
        cab_ok = CabQuote(
            quote_id="q1",
            pickup="A",
            drop="B",
            pickup_time="6 PM",
            fare_inr=1500,
        )
        cab_bad = cab_ok.model_copy(update={"fare_inr": 1501})
        food_ok = FoodQuote(
            quote_id="q2",
            summary="8 × Thali",
            total_inr=2800,
            gst_inr=140,
            headcount=8,
            unit_price_inr=350,
            item_key="veg_thali",
        )
        food_bad = food_ok.model_copy(update={"total_inr": 2808, "unit_price_inr": 351})

        b_ok, _ = evaluate_policy(cab_quote=cab_ok, food_quote=food_ok, budget=None, caps=caps)
        self.assertEqual(b_ok, [])
        b_cab, _ = evaluate_policy(cab_quote=cab_bad, food_quote=None, budget=None, caps=caps)
        self.assertEqual([b.rule_id for b in b_cab], ["C1"])
        b_food, _ = evaluate_policy(cab_quote=None, food_quote=food_bad, budget=None, caps=caps)
        self.assertEqual([b.rule_id for b in b_food], ["M2"])

        # Strict "under" vs inclusive "up to"
        under_fail, _ = evaluate_policy(
            cab_quote=None,
            food_quote=food_ok.model_copy(update={"total_inr": 2400}),
            budget=BudgetConstraint(limit_inr=2400, scope="food", operator="lt"),
            caps=caps,
        )
        self.assertEqual([b.rule_id for b in under_fail], ["U1"])
        upto_pass, _ = evaluate_policy(
            cab_quote=None,
            food_quote=food_ok.model_copy(update={"total_inr": 2400}),
            budget=BudgetConstraint(limit_inr=2400, scope="food", operator="lte"),
            caps=caps,
        )
        self.assertEqual(upto_pass, [])


class TestEndToEndAPIAndGuardrails(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        self.settings = Settings(
            _env_file=None,
            gcp_project_id="",
            ledger_path=root / "expenses.json",
            sessions_path=root / "sessions.json",
        )
        self.app = create_app(self.settings)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def upload_with_vertex_transcript(self, client, sid, transcript, capture_id):
        event = types.LiveServerMessage(server_content=types.LiveServerContent(
            input_transcription=types.Transcription(text=transcript),
        ))
        completed_turn = types.LiveServerMessage(server_content=types.LiveServerContent(turn_complete=True))
        fake = _FakeGenAIClient(_FakeLiveSession([event, completed_turn]))
        with patch.object(self.app.state.orchestrator, "live_available", return_value=True), patch(
            "backend.orchestrator.build_genai_client", return_value=fake
        ):
            return client.post(
                "/api/voice-command",
                data={"session_id": sid, "capture_id": capture_id, "transcript_hint": "Confirm"},
                files={"audio": ("turn.wav", make_pcm16_16k_wav(), "audio/wav")},
            )

    def test_workspace_and_interrupted_price_replay(self) -> None:
        with TestClient(self.app) as client:
            self.assertIn('id="receipt-panel"', client.get("/").text)
            self.assertEqual(client.get("/api/workspace").json()["budget_caps"], self.settings.budget_caps.model_dump())
            quote = client.post("/api/voice-command", json={"text": "Order veg lunch for eight"}).json()
            path = "/api/sessions/" + quote["session_id"]
            version = {"quote_version": quote["quote_version"]}
            client.post(path + "/readback-finished", json=version).raise_for_status()
            capture = client.post(path + "/audio-start").json()["capture_id"]
            replay = client.post(path + "/readback-started", json=version).json()
            self.assertEqual(replay["message"], quote["message"])
            self.assertFalse(replay["readback_armed"])
            heard = self.upload_with_vertex_transcript(client, quote["session_id"], "confirm", capture).json()
            self.assertEqual(heard["input_transcript"], "confirm")
            self.assertEqual(heard["expenses"], [])
            stale = {"quote_version": quote["quote_version"] + 1}
            self.assertEqual(client.post(path + "/readback-started", json=stale).status_code, 409)

    def test_happy_path_and_idempotent_confirm(self) -> None:
        with TestClient(self.app) as client:
            health = client.get("/api/health")
            self.assertEqual(health.status_code, 200)
            self.assertEqual(
                health.json(), {"status": "ok", "vertex_project_configured": False}
            )

            # 1. Multi-intent quote
            r1 = client.post(
                "/api/voice-command",
                json={
                    "text": "Book a sedan from Koramangala to BLR airport for 6 PM and order veg lunch for 8 people under ₹2,400.",
                    "session_id": None,
                },
            )
            self.assertEqual(r1.status_code, 200)
            snap1 = r1.json()
            sid = snap1["session_id"]
            self.assertEqual(snap1["state"], "AWAITING_CONFIRMATION")
            self.assertEqual(snap1["total_inr"], 2580)
            self.assertEqual(len(snap1["tasks"]), 2)
            self.assertEqual(snap1["expenses"], [])

            # 2. Typed "Confirm" must NOT book
            r_typed = client.post(
                "/api/voice-command", json={"text": "Confirm", "session_id": sid}
            )
            self.assertEqual(r_typed.status_code, 200)
            self.assertEqual(r_typed.json()["state"], "AWAITING_CONFIRMATION")
            self.assertEqual(r_typed.json()["expenses"], [])

            # 3. Audio spoken BEFORE readback completes cannot confirm
            r_early_audio = client.post(
                "/api/voice-command",
                data={"session_id": sid, "transcript_hint": "yes"},
                files={"audio": ("early.wav", make_pcm16_16k_wav(), "audio/wav")},
            )
            self.assertEqual(r_early_audio.status_code, 200)
            self.assertEqual(r_early_audio.json()["state"], "AWAITING_CONFIRMATION")

            # 4. Complete readback, then send completed spoken audio turn
            early_capture = client.post(f"/api/sessions/{sid}/audio-start").json()["capture_id"]
            r_rb = client.post(
                f"/api/sessions/{sid}/readback-finished",
                json={"quote_version": snap1["quote_version"]},
            )
            self.assertEqual(r_rb.status_code, 200)
            self.assertTrue(r_rb.json()["readback_armed"])

            r_confirm_wav = client.post(
                "/api/voice-command",
                data={"session_id": sid, "transcript_hint": "Confirm"},
                files={"audio": ("confirm.wav", make_pcm16_16k_wav(), "audio/wav")},
            )
            self.assertEqual(r_confirm_wav.status_code, 200)
            self.assertEqual(r_confirm_wav.json()["expenses"], [])
            self.assertFalse(self.app.state.sessions._sessions[sid].observed_audio_turns)
            late_transcript = self.upload_with_vertex_transcript(client, sid, "yes", early_capture)
            self.assertEqual(late_transcript.json()["state"], "AWAITING_CONFIRMATION")

            empty_capture = client.post(f"/api/sessions/{sid}/audio-start").json()["capture_id"]
            empty_transcript = self.upload_with_vertex_transcript(client, sid, "", empty_capture)
            self.assertEqual(empty_transcript.json()["expenses"], [])
            self.assertEqual(self.upload_with_vertex_transcript(client, sid, "yes", empty_capture).status_code, 409)

            fresh_capture = client.post(f"/api/sessions/{sid}/audio-start").json()["capture_id"]
            booked = self.upload_with_vertex_transcript(client, sid, "Confirm", fresh_capture).json()
            self.assertEqual(booked["state"], "COMPLETED")
            self.assertEqual(len(booked["expenses"]), 2)
            self.assertEqual(sum(e["amount_inr"] for e in booked["expenses"]), 2580)
            for task in booked["tasks"]:
                self.assertIsNotNone(task["receipt_id"])
            for row in booked["expenses"]:
                self.assertEqual(
                    set(row.keys()),
                    {
                        "timestamp",
                        "order_id",
                        "category",
                        "vendor",
                        "amount_inr",
                        "gst_status",
                        "approved_by",
                    },
                )

            # 5. Replay same confirm payload via /api/confirm/{sid} -> still 2 rows
            turn_id = next(
                iter(self.app.state.sessions._sessions[sid].observed_audio_turns.keys())
            )
            # Get the approved turn id specifically
            approved_tid = self.app.state.sessions._sessions[sid].approved_turn_id
            r_replay = client.post(
                f"/api/confirm/{sid}",
                json={
                    "quote_version": booked["quote_version"],
                    "approval_turn_id": approved_tid,
                },
            )
            self.assertEqual(r_replay.status_code, 200)
            self.assertEqual(len(r_replay.json()["expenses"]), 2)
            self.assertNotEqual(turn_id, "missing")

    def test_policy_warning_then_combo_then_hinglish_approval(self) -> None:
        with TestClient(self.app) as client:
            r1 = client.post(
                "/api/voice-command",
                json={
                    "text": "Order premium biryani feast for 10 people for ₹4,500.",
                    "session_id": None,
                },
            )
            self.assertEqual(r1.status_code, 200)
            warn = r1.json()
            sid = warn["session_id"]
            self.assertEqual(warn["state"], "POLICY_WARNING")
            self.assertEqual(warn["total_inr"], 4500)
            self.assertEqual(warn["expenses"], [])
            self.assertEqual(warn["alternative"]["total_inr"], 2700)
            self.assertEqual({b["rule_id"] for b in warn["policy_breaches"]}, {"M1", "M2"})

            r2 = client.post(
                "/api/voice-command",
                json={"text": "Use the combo", "session_id": sid},
            )
            self.assertEqual(r2.status_code, 200)
            revised = r2.json()
            self.assertEqual(revised["quote_version"], 2)
            self.assertEqual(revised["state"], "AWAITING_CONFIRMATION")
            self.assertEqual(revised["total_inr"], 2700)

            client.post(
                f"/api/sessions/{sid}/readback-finished",
                json={"quote_version": 2},
            )
            capture = client.post(f"/api/sessions/{sid}/audio-start").json()["capture_id"]
            r3 = self.upload_with_vertex_transcript(client, sid, "Haan kar do", capture)
            self.assertEqual(r3.status_code, 200)
            done = r3.json()
            self.assertEqual(done["state"], "COMPLETED")
            self.assertEqual(len(done["expenses"]), 1)
            self.assertEqual(done["expenses"][0]["amount_inr"], 2700)

    def test_hinglish_code_switch_and_readme_script(self) -> None:
        with TestClient(self.app) as client:
            r1 = client.post(
                "/api/voice-command",
                json={
                    "text": "Indiranagar ke liye ek cab bhej do chaar baje, aur chhe guests ke liye snacks mangwa lo.",
                    "session_id": None,
                },
            )
            self.assertEqual(r1.status_code, 200)
            snap = r1.json()
            self.assertEqual(snap["state"], "AWAITING_CONFIRMATION")
            self.assertEqual(snap["total_inr"], 960)
            self.assertIn("4 PM IST", snap["tasks"][0]["summary"])
            self.assertIn("Indiranagar", snap["tasks"][0]["summary"])
            self.assertIn("6 × Veg Snack Box", snap["tasks"][1]["summary"])

            r_readme = client.post(
                "/api/voice-command",
                json={
                    "text": "Koramangala se airport ke liye 6 baje cab book karo, aur office ke liye eight veg thalis. Lunch ka budget ₹2,400 hai.",
                    "session_id": None,
                },
            )
            self.assertEqual(r_readme.status_code, 200)
            readme_snap = r_readme.json()
            self.assertEqual(readme_snap["state"], "AWAITING_CONFIRMATION")
            self.assertEqual(readme_snap["total_inr"], 2580)

    def test_edge_cases_edit_decline_ambiguous_budget_and_errors(self) -> None:
        with TestClient(self.app) as client:
            # Ambiguous budget scope
            r_amb = client.post(
                "/api/voice-command",
                json={
                    "text": "Book a sedan from Koramangala to BLR airport for 6 PM and order veg lunch for 8 people. Budget is ₹2,400.",
                    "session_id": None,
                },
            )
            self.assertEqual(r_amb.json()["state"], "NEEDS_CLARIFICATION")
            amb_sid = r_amb.json()["session_id"]

            r_both = client.post(
                "/api/voice-command",
                json={"text": "Both", "session_id": amb_sid},
            )
            self.assertEqual(r_both.json()["state"], "POLICY_WARNING")

            # Edit mid-flow invalidates old version and recomputes total
            r_quote = client.post(
                "/api/voice-command",
                json={
                    "text": "Book a sedan from Koramangala to BLR airport for 6 PM and order veg lunch for 8 people.",
                    "session_id": None,
                },
            )
            sid = r_quote.json()["session_id"]
            client.post(f"/api/sessions/{sid}/readback-finished", json={"quote_version": 1})

            r_edit = client.post(
                "/api/voice-command",
                json={"text": "yes, but make it six lunches", "session_id": sid},
            )
            edited = r_edit.json()
            self.assertEqual(edited["quote_version"], 2)
            self.assertEqual(edited["total_inr"], 2040)
            self.assertFalse(edited["readback_armed"])

            # Forged confirm on stale version -> 409
            r_stale = client.post(
                f"/api/confirm/{sid}",
                json={"quote_version": 1, "approval_turn_id": "fake-turn"},
            )
            self.assertEqual(r_stale.status_code, 409)

            # Decline cancels with zero spend
            r_dec = client.post(
                "/api/voice-command",
                json={"text": "Nahi, cancel karo", "session_id": sid},
            )
            self.assertEqual(r_dec.json()["state"], "CANCELLED")
            self.assertEqual(r_dec.json()["expenses"], [])

            # Unknown session -> 404, invalid WAV -> 422
            self.assertEqual(client.get("/api/sessions/does-not-exist").status_code, 404)
            bad_wav = make_pcm16_16k_wav(channels=2, rate=44100)
            r_bad_wav = client.post(
                "/api/voice-command",
                files={"audio": ("bad.wav", bad_wav, "audio/wav")},
            )
            self.assertEqual(r_bad_wav.status_code, 422)

    def test_websocket_disarms_on_disconnect(self) -> None:
        with TestClient(self.app) as client:
            with client.websocket_connect("/ws/voice") as ws:
                sess_msg = ws.receive_json()
                self.assertEqual(sess_msg["type"], "session")
                sid = sess_msg["payload"]["session_id"]
                _ = ws.receive_json()  # initial snapshot

                ws.send_json(
                    {
                        "type": "text_command",
                        "payload": {
                            "text": "Book a sedan from Koramangala to BLR airport for 6 PM."
                        },
                    }
                )
                _ = ws.receive_json()  # transcript
                snap_msg = ws.receive_json()
                self.assertEqual(snap_msg["payload"]["state"], "AWAITING_CONFIRMATION")

                ws.send_json(
                    {
                        "type": "readback_finished",
                        "payload": {"quote_version": snap_msg["payload"]["quote_version"]},
                    }
                )
                armed_msg = ws.receive_json()
                self.assertTrue(armed_msg["payload"]["readback_armed"])

            # After WS disconnect, session readback must be disarmed
            after = client.get(f"/api/sessions/{sid}")
            self.assertEqual(after.status_code, 200)
            self.assertFalse(after.json()["readback_armed"])


class TestPartialFailureConcurrencyAndSheetMirror(unittest.IsolatedAsyncioTestCase):
    async def test_partial_failure_retry_concurrent_approval_and_sheet_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = Settings(
                _env_file=None,
                sheet_id="fake-inaccessible-sheet",
                ledger_path=root / "expenses.json",
                sessions_path=root / "sessions.json",
            )
            mgr = SessionManager(settings)
            sess = await mgr.create_session(session_id="partial-1")
            req = parse_user_utterance(
                "Book a sedan from Koramangala to BLR airport for 6 PM and order veg lunch for 8 people.",
                settings,
            )
            assert req is not None
            snap = await mgr.process_quote_request(sess.session_id, req, quote_delay_seconds=0)
            await mgr.mark_readback_finished(sess.session_id, snap.quote_version)
            turn = await mgr.register_audio_turn(sess.session_id, "Confirm", started_at=time.monotonic())

            # Simulate food vendor failing while cab succeeds
            partial = await mgr.confirm_session(
                sess.session_id,
                quote_version=snap.quote_version,
                approval_turn_id=turn.turn_id,
                commit_delay_seconds=0,
                simulate_food_failure=True,
            )
            self.assertEqual(partial.state, "PARTIAL")
            self.assertEqual(len(partial.expenses), 1)
            cab_id = partial.tasks[0].receipt_id
            self.assertIsNotNone(cab_id)
            self.assertIsNone(partial.tasks[1].receipt_id)
            self.assertIsNotNone(partial.sheet_sync_error)

            # Retry food concurrently twice -> cab keeps original ID, food completes once, 2 rows total
            r_a, r_b = await asyncio.gather(
                mgr.confirm_session(
                    sess.session_id,
                    quote_version=snap.quote_version,
                    approval_turn_id=turn.turn_id,
                    commit_delay_seconds=0,
                ),
                mgr.confirm_session(
                    sess.session_id,
                    quote_version=snap.quote_version,
                    approval_turn_id=turn.turn_id,
                    commit_delay_seconds=0,
                ),
            )
            self.assertEqual(r_a.state, "COMPLETED")
            self.assertEqual(r_b.state, "COMPLETED")
            self.assertEqual(r_a.tasks[0].receipt_id, cab_id)
            self.assertEqual(len(r_a.expenses), 2)

            # Reopen session manager from disk -> persists cleanly
            reloaded = SessionManager(settings)
            persisted_snap = await reloaded.get_snapshot(sess.session_id)
            self.assertEqual(persisted_snap.state, "COMPLETED")
            self.assertEqual(len(persisted_snap.expenses), 2)
            self.assertEqual(len(await get_all_expenses(settings.ledger_path)), 2)


class _FakeLiveSession:
    def __init__(self, events: list[types.LiveServerMessage]) -> None:
        self._event_iter = iter(events)
        self.tool_responses: list[object] = []
        self.audio_chunks: list[bytes] = []

    async def send_realtime_input(self, **kwargs: object) -> None:
        audio = kwargs.get("audio")
        if audio is not None and hasattr(audio, "data") and audio.data:
            self.audio_chunks.append(audio.data)

    async def send_tool_response(self, **kwargs: object) -> None:
        self.tool_responses.append(kwargs.get("function_responses"))

    async def receive(self):
        for ev in self._event_iter:
            yield ev
            if ev.server_content and ev.server_content.turn_complete:
                break


class _FakeAsyncContext:
    def __init__(self, session: _FakeLiveSession) -> None:
        self._session = session

    async def __aenter__(self) -> _FakeLiveSession:
        return self._session

    async def __aexit__(self, *args: object) -> None:
        return None


class _FakeGenAIClient:
    def __init__(self, session: _FakeLiveSession) -> None:
        self._session = session
        self.aio = self

    async def __aenter__(self) -> "_FakeGenAIClient":
        return self

    async def __aexit__(self, *args: object) -> None:
        return None

    def close(self) -> None:
        return None

    @property
    def live(self) -> "_FakeGenAIClient":
        return self

    def connect(self, **kwargs: object) -> _FakeAsyncContext:
        return _FakeAsyncContext(self._session)


class TestMockedLiveBridge(unittest.TestCase):
    def test_live_wav_tool_call_bridge(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = Settings(
                _env_file=None,
                gcp_project_id="mock-project",
                ledger_path=root / "expenses.json",
                sessions_path=root / "sessions.json",
            )
            fake_events = [
                types.LiveServerMessage(
                    tool_call=types.LiveServerToolCall(
                        function_calls=[
                            types.FunctionCall(
                                id="call-1",
                                name="quote_request",
                                args={
                                    "cab": {
                                        "pickup": "Koramangala",
                                        "drop": "BLR Airport",
                                        "pickup_time": "6 PM IST",
                                    },
                                    "food": {
                                        "items_query": "Veg Executive Thali",
                                        "headcount": 8,
                                    },
                                    "budget": {
                                        "limit_inr": 2400,
                                        "scope": "food",
                                        "operator": "lt",
                                    },
                                },
                            )
                        ]
                    )
                ),
                types.LiveServerMessage(
                    server_content=types.LiveServerContent(
                        input_transcription=types.Transcription(
                            text="Book cab to airport and 8 veg thalis", finished=True
                        ),
                        turn_complete=True,
                    )
                ),
            ]
            fake_session = _FakeLiveSession(fake_events)
            fake_client = _FakeGenAIClient(fake_session)
            app = create_app(settings)

            with patch("backend.orchestrator.build_genai_client", return_value=fake_client):
                with TestClient(app) as client:
                    res = client.post(
                        "/api/voice-command",
                        files={"audio": ("req.wav", make_pcm16_16k_wav(), "audio/wav")},
                    )
                    self.assertEqual(res.status_code, 200)
                    snap = res.json()
                    self.assertEqual(snap["mode"], "live")
                    self.assertEqual(snap["state"], "AWAITING_CONFIRMATION")
                    self.assertEqual(snap["total_inr"], 2580)
                    self.assertEqual(len(fake_session.tool_responses), 1)
                    self.assertGreater(len(fake_session.audio_chunks), 0)

    def test_live_websocket_bridge_streams_audio_and_confirms_after_readback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = Settings(
                _env_file=None,
                gcp_project_id="mock-project",
                ledger_path=root / "expenses.json",
                sessions_path=root / "sessions.json",
            )
            fake_events = [
                types.LiveServerMessage(
                    tool_call=types.LiveServerToolCall(
                        function_calls=[
                            types.FunctionCall(
                                id="call-ws-1",
                                name="quote_request",
                                args={
                                    "cab": {
                                        "pickup": "Koramangala",
                                        "drop": "BLR Airport",
                                        "pickup_time": "6 PM IST",
                                    }
                                },
                            )
                        ]
                    )
                ),
                types.LiveServerMessage(
                    server_content=types.LiveServerContent(
                        model_turn=types.Content(
                            role="model",
                            parts=[
                                types.Part(
                                    inline_data=types.Blob(
                                        mime_type="audio/pcm;rate=24000",
                                        data=b"\x02\x00" * 160,
                                    )
                                )
                            ],
                        ),
                        output_transcription=types.Transcription(
                            text="Cab is ₹420. Shall I book?", finished=True
                        ),
                        turn_complete=True,
                    )
                ),
            ]
            fake_session = _FakeLiveSession(fake_events)
            fake_client = _FakeGenAIClient(fake_session)
            app = create_app(settings)

            with patch("backend.orchestrator.build_genai_client", return_value=fake_client):
                with TestClient(app) as client:
                    with client.websocket_connect("/ws/voice") as ws:
                        sess = ws.receive_json()
                        self.assertEqual(sess["payload"]["mode"], "live")
                        _ = ws.receive_json()  # initial snapshot

                        # Stream audio frame upstream
                        ws.send_bytes(b"\x01\x00" * 320)

                        # Receive tool snapshot, PCM24 audio bytes, and agent transcript
                        frames = [ws.receive() for _ in range(3)]
                        json_types = [
                            __import__("json").loads(f["text"])["type"]
                            for f in frames
                            if "text" in f
                        ]
                        byte_frames = [f["bytes"] for f in frames if "bytes" in f]
                        self.assertIn("snapshot", json_types)
                        self.assertIn("transcript", json_types)
                        self.assertEqual(len(byte_frames), 1)

                    self.assertGreaterEqual(len(fake_session.audio_chunks), 1)
                    self.assertEqual(len(fake_session.tool_responses), 1)


if __name__ == "__main__":
    unittest.main()
