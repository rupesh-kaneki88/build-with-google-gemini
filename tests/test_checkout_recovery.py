"""Regression cases for durable approvals, receipts and conversational edits."""

import asyncio
import hashlib
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from google.genai import types

from tests.test_backend import _FakeLiveSession, _FakeGenAIClient
from backend.config import Settings
from backend.orchestrator import LiveInputClock, VoiceOrchestrator
from backend.policy_engine import (
    ApprovalConflictError,
    CabRequestSpec,
    FoodRequestSpec,
    QuoteRequestInput,
    SessionManager,
)
from backend.tools.ledger_tool import get_all_expenses, log_expense
from backend.tools.mobility_tool import book_cab
from backend.tools.ondc_food_tool import place_food_order


class TestCheckoutRecovery(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.settings = Settings(
            _env_file=None, gcp_project_id="", sheet_id="",
            ledger_path=Path(tmp.name) / "expenses.json",
            sessions_path=Path(tmp.name) / "sessions.json",
        )
        self.manager = SessionManager(self.settings)
        self.sid = (await self.manager.create_session()).session_id
        self.req = QuoteRequestInput(
            cab=CabRequestSpec(drop="BLR Airport", pickup_time="6 PM"),
            food=FoodRequestSpec(items_query="thali", headcount=8),
        )

    async def quote(self, req):
        return await self.manager.process_quote_request(self.sid, req, quote_delay_seconds=0)

    async def approve(self, quote):
        await self.manager.mark_readback_finished(self.sid, quote.quote_version)
        return await self.manager.register_audio_turn(self.sid, "confirm", started_at=time.monotonic())

    async def commit(self, turn, **kwargs):
        return await self.manager.confirm_session(
            self.sid, quote_version=turn.quote_version, approval_turn_id=turn.turn_id,
            commit_delay_seconds=0, **kwargs,
        )

    async def test_partial_food_edit_keeps_original_cab(self):
        turn = await self.approve(await self.quote(self.req))
        partial = await self.commit(turn, simulate_food_failure=True)
        cab_id = partial.tasks[0].receipt_id
        await self.quote(QuoteRequestInput(food=FoodRequestSpec(headcount=0)))
        revised = await self.quote(QuoteRequestInput(
            cab=self.req.cab, food=FoodRequestSpec(headcount=6),
        ))
        self.assertEqual(revised.tasks[0].receipt_id, cab_id)
        self.assertEqual(revised.expenses[0]["order_id"], cab_id)
        self.assertIn("1,620", revised.message)
        with self.assertRaises(ApprovalConflictError):
            await self.commit(turn)
        with patch("backend.policy_engine.book_cab", side_effect=AssertionError("booked cab twice")):
            done = await self.commit(await self.approve(revised))
        self.assertEqual(done.state, "COMPLETED")
        self.assertEqual([row["amount_inr"] for row in done.expenses], [420, 1620])

    async def test_ledger_error_then_restart_and_replay(self):
        turn = await self.approve(await self.quote(self.req))

        async def fail_food_row(**row):
            if row["category"] == "food":
                raise OSError("Temporary write failure")
            return await log_expense(**row)

        with patch("backend.policy_engine.log_expense", side_effect=fail_food_row):
            partial = await self.commit(turn)
        self.assertEqual(partial.state, "PARTIAL")
        original_ids = [t.receipt_id for t in partial.tasks]
        self.assertTrue(all(original_ids))
        self.assertEqual(len(partial.expenses), 1)
        self.assertEqual(partial.retry_approval_turn_id, turn.turn_id)
        with self.assertRaises(ApprovalConflictError):
            await self.quote(QuoteRequestInput(food=FoodRequestSpec(headcount=6)))
        self.manager = SessionManager(self.settings)
        with patch("backend.policy_engine.book_cab") as cab, patch("backend.policy_engine.place_food_order") as food:
            await self.manager.resume_interrupted()
            done = await self.commit(turn)
            cab.assert_not_called()
            food.assert_not_called()
        self.assertEqual(done.state, "COMPLETED")
        self.assertEqual([row["order_id"] for row in done.expenses], original_ids)

    async def test_interruption_after_dispatch_reuses_persisted_approval(self):
        turn = await self.approve(await self.quote(self.req))
        with patch("backend.policy_engine.log_expense", side_effect=asyncio.CancelledError):
            with self.assertRaises(asyncio.CancelledError):
                await self.commit(turn)
        self.manager = SessionManager(self.settings)
        self.assertEqual((await self.manager.get_snapshot(self.sid)).state, "EXECUTING")
        with patch("backend.policy_engine.book_cab") as cab, patch("backend.policy_engine.place_food_order") as food:
            await self.manager.resume_interrupted()
            cab.assert_not_called()
            food.assert_not_called()
        self.assertEqual(len((await self.commit(turn)).expenses), 2)

    async def test_receipt_keys_and_immutable_ledger(self):
        await self.quote(self.req)
        record = self.manager._sessions[self.sid]
        for category, vendor, quote, key_field in (
            ("cab", book_cab, record.cab_quote, "booking_id"),
            ("food", place_food_order, record.food_quote, "order_id"),
        ):
            # The old three-digit format had only 900 identities per category.
            ids = {
                (await vendor(quote, f"session-{n}:v1:{category}", delay_seconds=0))[key_field]
                for n in range(901)
            }
            self.assertEqual(len(ids), 901)
        first = await log_expense("CAB-882", "cab", "Demo", 420, ledger_path=self.settings.ledger_path)
        again = await log_expense("CAB-882", "cab", "Demo", 420, timestamp="later", ledger_path=self.settings.ledger_path)
        self.assertEqual(first, again)
        with self.assertRaises(ValueError):
            await log_expense("CAB-882", "cab", "Demo", 650, ledger_path=self.settings.ledger_path)
        self.assertEqual(await get_all_expenses(self.settings.ledger_path), [first])

    async def test_clarification_accepts_short_replies(self):
        router = VoiceOrchestrator(self.settings, self.manager)
        ask = await router.handle_text_command(text="Order veg lunch", session_id=self.sid)
        self.assertEqual(ask.clarification_field, "headcount")
        answer = await router.handle_text_command(text="Eight", session_id=self.sid)
        self.assertEqual((answer.state, answer.total_inr), ("AWAITING_CONFIRMATION", 2160))
        cab = await router.handle_text_command(text="Book a cab")
        dest = await router.handle_text_command(text="Indiranagar", session_id=cab.session_id)
        self.assertEqual(dest.clarification_field, "pickup_time")
        ready = await router.handle_text_command(text="Chaar baje", session_id=cab.session_id)
        self.assertEqual(ready.state, "AWAITING_CONFIRMATION")
        self.assertIn("4 PM", ready.tasks[0].summary)

    async def test_old_capture_cannot_approve_after_rearm_or_edit(self):
        q = await self.quote(self.req)
        await self.manager.mark_readback_finished(self.sid, q.quote_version)
        start = time.monotonic()
        await self.manager.disarm_readback(self.sid)
        await self.manager.mark_readback_finished(self.sid, q.quote_version)
        turn = await self.manager.register_audio_turn(self.sid, "confirm", started_at=start)
        self.assertFalse(turn.arrived_after_readback)
        revised = await self.quote(QuoteRequestInput(food=FoodRequestSpec(headcount=6)))
        await self.manager.mark_readback_finished(self.sid, revised.quote_version)
        turn = await self.manager.register_audio_turn(self.sid, "confirm", started_at=start)
        with self.assertRaises(ApprovalConflictError):
            await self.commit(turn)

    async def test_legacy_interrupted_checkout_recovers_existing_short_receipt(self):
        quote = await self.quote(self.req)
        journal = json.loads(self.settings.sessions_path.read_text())
        journal[self.sid]["state"] = "EXECUTING"
        self.settings.sessions_path.write_text(json.dumps(journal))
        key = f"{self.sid}:v{quote.quote_version}:cab"
        number = int(hashlib.sha256(key.encode()).hexdigest()[:6], 16) % 900 + 100
        legacy_id = f"CAB-{number}"
        await log_expense(legacy_id, "cab", quote.tasks[0].vendor, 420,
                          ledger_path=self.settings.ledger_path)
        self.manager = SessionManager(self.settings)
        await self.manager.resume_interrupted()
        recovered = await self.manager.get_snapshot(self.sid)
        self.assertEqual(recovered.state, "PARTIAL")
        self.assertFalse(recovered.readback_armed)
        self.assertEqual(recovered.tasks[0].receipt_id, legacy_id)
        with patch("backend.policy_engine.book_cab") as cab:
            done = await self.commit(await self.approve(recovered))
            cab.assert_not_called()
        self.assertEqual(len(done.expenses), 2)

    async def test_websocket_late_transcript_keeps_audio_start_time(self):
        await self.quote(self.req)
        incoming, outgoing, cloud = asyncio.Queue(), asyncio.Queue(), asyncio.Queue()
        upstream = asyncio.Event()

        class LiveSession(_FakeLiveSession):
            async def receive(inner_self):
                yield await cloud.get()

            async def send_realtime_input(inner_self, **kwargs):
                await super().send_realtime_input(**kwargs)
                upstream.set()

        router = VoiceOrchestrator(self.settings, self.manager)
        live = _FakeGenAIClient(LiveSession([]))

        async def next_message(kind):
            frame = await asyncio.wait_for(outgoing.get(), 3)
            self.assertEqual(frame["type"], kind)
            return frame["payload"]

        async def send_audio():
            upstream.clear()
            await incoming.put({"type": "websocket.receive", "bytes": bytes(320)})
            await asyncio.wait_for(upstream.wait(), 2)
            await incoming.put({"type": "websocket.receive", "text": '{"type":"audio_end"}'})

        def transcript():
            return types.LiveServerMessage(server_content=types.LiveServerContent(
                input_transcription=types.Transcription(text="Confirm"),
                turn_complete=True,
            ))

        with patch.object(router, "live_available", return_value=True), patch(
            "backend.orchestrator.build_genai_client", return_value=live
        ):
            bridge = asyncio.create_task(router.run_ws_session(
                session_id=self.sid, send_json=outgoing.put,
                send_bytes=outgoing.put, receive_ws=incoming.get, push_to_talk=True,
            ))
            try:
                await next_message("session")
                await next_message("snapshot")
                await send_audio()
                await incoming.put({"type": "websocket.receive", "text": json.dumps({
                    "type": "readback_finished", "payload": {"quote_version": 1},
                })})
                await next_message("snapshot")
                await cloud.put(transcript())
                early = await next_message("transcript")
                with self.assertRaises(ApprovalConflictError):
                    await self.manager.confirm_session(
                        self.sid, quote_version=1, approval_turn_id=early["turn_id"],
                    )
                await send_audio()
                await cloud.put(transcript())
                await next_message("transcript")
                completed = await next_message("snapshot")
                self.assertEqual(completed["state"], "COMPLETED")
                self.assertEqual(len(completed["expenses"]), 2)
            finally:
                await incoming.put({"type": "websocket.disconnect"})
                await asyncio.wait_for(bridge, 3)

    def test_delayed_transcripts_distinguish_queued_captures(self):
        clock = LiveInputClock()
        with patch("backend.orchestrator.time.monotonic", side_effect=[10.0, 20.0]):
            clock.receive_pcm(bytes(3200))
            clock.end_capture()
            clock.receive_pcm(bytes(3200))
            clock.end_capture()
        self.assertEqual(clock.transcript_start(None), 10.0)
        self.assertEqual(clock.transcript_start("0.05s"), 10.0)
        clock.end_transcript()
        self.assertEqual(clock.transcript_start(None), 20.0)
        self.assertEqual(clock.transcript_start("0.15s"), 20.0)
        clock.end_transcript()
        self.assertIsNone(clock.transcript_start(None))
