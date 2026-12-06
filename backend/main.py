"""HTTP and WebSocket entry points for the local Silky backend."""

import asyncio
import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, Literal, Optional

from fastapi import FastAPI, HTTPException, Query, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from backend.config import REPO_ROOT, Settings
from backend.dashboard import dashboard_router
from backend.db import SilkyDatabase
from backend.orchestrator import VoiceOrchestrator
from backend.policy_engine import (
    ApprovalConflictError,
    SessionManager,
    SessionNotFoundError,
    Snapshot,
)
from backend.speech import SpeechService

logger = logging.getLogger(__name__)


def _configure_timestamp_logging() -> None:
    """Ensure Silky backend and uvicorn console logs include millisecond timestamps."""
    fmt = "%(asctime)s.%(msecs)03d %(levelname)s %(name)s: %(message)s"
    datefmt = "%H:%M:%S"
    formatter = logging.Formatter(fmt=fmt, datefmt=datefmt)

    backend_log = logging.getLogger("backend")
    backend_log.setLevel(logging.INFO)
    if not backend_log.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(formatter)
        backend_log.addHandler(handler)
        backend_log.propagate = False

    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        uv_log = logging.getLogger(name)
        for handler in uv_log.handlers:
            existing = handler.formatter
            existing_fmt = getattr(existing, "_fmt", "") or ""
            if existing is not None and "%(asctime)s" not in existing_fmt:
                new_fmt = f"%(asctime)s.%(msecs)03d {existing_fmt}"
                try:
                    kwargs: dict[str, Any] = {"fmt": new_fmt, "datefmt": datefmt}
                    if hasattr(existing, "use_colors"):
                        kwargs["use_colors"] = existing.use_colors
                    handler.setFormatter(type(existing)(**kwargs))
                except Exception:  # noqa: BLE001
                    existing._fmt = new_fmt
                    existing.datefmt = datefmt
                    existing._style._fmt = new_fmt


def create_app(settings: Optional[Settings] = None) -> FastAPI:
    """Create the configured FastAPI application instance."""

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        _configure_timestamp_logging()
        resolved_settings = settings or Settings()
        db: Optional[SilkyDatabase] = None
        if resolved_settings.use_database:
            db = SilkyDatabase(resolved_settings)
            await asyncio.to_thread(
                db.initialize_sync,
                legacy_ledger_path=resolved_settings.ledger_path,
                legacy_sessions_path=resolved_settings.sessions_path,
            )
        session_manager = SessionManager(resolved_settings, db=db)
        await session_manager.resume_interrupted()
        speech_service = SpeechService(resolved_settings)
        orchestrator = VoiceOrchestrator(resolved_settings, session_manager, speech=speech_service)
        application.state.settings = resolved_settings
        application.state.db = db
        application.state.sessions = session_manager
        application.state.orchestrator = orchestrator
        application.state.speech = speech_service
        application.state.dashboard_sessions = {}
        try:
            yield
        finally:
            await session_manager.close()
            await speech_service.close()
            if db is not None:
                await db.close()

    application = FastAPI(title="Silky API", lifespan=lifespan)
    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    class Health(BaseModel):
        status: Literal["ok"]
        vertex_project_configured: bool

    class VoiceCommandBody(BaseModel):
        model_config = ConfigDict(extra="forbid")

        text: str = Field(min_length=1)
        session_id: Optional[str] = None

    class ConfirmBody(BaseModel):
        model_config = ConfigDict(extra="forbid")

        quote_version: int = Field(ge=1)
        approval_turn_id: str = Field(min_length=1)

    class ReadbackBody(BaseModel):
        model_config = ConfigDict(extra="forbid")

        quote_version: int = Field(ge=1)

    @application.get("/api/health", tags=["service"])
    async def health(request: Request) -> Health:
        """Report local service health and whether a Vertex project ID was supplied."""
        return Health(
            status="ok",
            vertex_project_configured=bool(request.app.state.settings.gcp_project_id),
        )

    @application.get("/api/workspace", tags=["service"])
    async def workspace(request: Request) -> dict:
        settings = request.app.state.settings
        profile = settings.coordinator_profile
        return {
            "budget_caps": settings.budget_caps.model_dump(),
            "office_configured": bool(profile.office_configured and profile.contact_phone),
            "office_name": profile.office_name,
            "office_location": profile.office_location,
            "delivery_location": profile.default_delivery_location,
            "timezone": profile.timezone,
        }

    @application.post("/api/voice-command", response_model=Snapshot, tags=["voice"])
    async def voice_command(request: Request) -> Snapshot:
        """Process a JSON text command or a multipart 16 kHz mono PCM WAV audio upload."""
        orchestrator: VoiceOrchestrator = request.app.state.orchestrator
        content_type = (request.headers.get("content-type") or "").lower()

        if "multipart/form-data" in content_type:
            form = await request.form()
            try:
                audio_file = form.get("audio")
                if audio_file is None or not hasattr(audio_file, "read"):
                    raise HTTPException(
                        status_code=422,
                        detail="Multipart payload must include an 'audio' WAV file.",
                    )
                wav_bytes = await audio_file.read()
                raw_session_id = form.get("session_id")
                session_id = str(raw_session_id).strip() if raw_session_id else None
                capture_id = form.get("capture_id")
                raw_hint = form.get("transcript_hint")
                transcript_hint = str(raw_hint).strip() if raw_hint else None
            finally:
                await form.close()
            try:
                snap = await orchestrator.handle_wav_upload(
                    wav_bytes=wav_bytes,
                    session_id=session_id or None,
                    transcript_hint=transcript_hint,
                    capture_id=str(capture_id) if capture_id else None,
                )
                if snap.message and snap.state != "IDLE":
                    request.app.state.speech.prefetch(snap.speech_to_prefetch, language=snap.language)
                return snap
            except SessionNotFoundError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            except ApprovalConflictError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc

        try:
            raw_json = await request.json()
            body = VoiceCommandBody.model_validate(raw_json)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=exc.errors()) from exc
        except Exception as exc:
            raise HTTPException(status_code=422, detail="Invalid JSON request body.") from exc

        try:
            snap = await orchestrator.handle_text_command(
                text=body.text, session_id=body.session_id
            )
            if snap.message and snap.state != "IDLE":
                request.app.state.speech.prefetch(snap.speech_to_prefetch, language=snap.language)
            return snap
        except SessionNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ApprovalConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @application.post("/api/sessions/{session_id}/audio-start", tags=["voice"])
    async def audio_start(session_id: str, request: Request) -> dict[str, str]:
        """Start a microphone turn for a subsequent WAV upload."""
        try:
            capture_id = await request.app.state.sessions.begin_wav_capture(session_id)
        except SessionNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"capture_id": capture_id}

    @application.post("/api/sessions/{session_id}/readback-started", response_model=Snapshot, tags=["voice"])
    async def readback_started(session_id: str, body: ReadbackBody, request: Request) -> Snapshot:
        """Invalidate earlier playback evidence and return the authoritative price readback."""
        try:
            return await request.app.state.sessions.disarm_readback(session_id, quote_version=body.quote_version)
        except SessionNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ApprovalConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @application.get("/api/sessions/{session_id}/speech", tags=["voice"])
    async def session_speech(
        session_id: str,
        request: Request,
        quote_version: int = Query(ge=0),
        prompt: Optional[Literal["anything_else", "executing", "reply"]] = Query(default=None),
    ) -> Response:
        try:
            snapshot = await request.app.state.sessions.get_snapshot(session_id)
        except SessionNotFoundError as exc:
            raise HTTPException(404, str(exc)) from exc
        if snapshot.quote_version != quote_version:
            raise HTTPException(409, "The request changed before playback.")
        settings = request.app.state.settings
        if settings.cloud_ready_reason:
            raise HTTPException(503, "Spoken replies need a configured Vertex project.")
        if prompt == "reply":
            spoken_text = snapshot.message
        elif prompt == "anything_else":
            spoken_text = (
                "Confirm karne se pehle kya aap kuch aur add ya change karna chahte hain?"
                if snapshot.language == "hinglish"
                else "Would you like to do anything else, or make any changes before confirming?"
            )
        elif prompt == "executing":
            spoken_text = (
                "Approved! Aapka order place kar rahi hoon."
                if snapshot.language == "hinglish"
                else "Approved! Placing your order now."
            )
        else:
            spoken_text = (
                snapshot.readback_message
                if snapshot.readback_message and not snapshot.retry_approval_turn_id
                else snapshot.message
            )
        try:
            async with asyncio.timeout(25):
                audio = await request.app.state.speech.synthesize(
                    spoken_text, language=snapshot.language
                )
        except Exception as exc:
            logger.warning("Vertex speech generation failed (%s)", type(exc).__name__)
            raise HTTPException(502, "Voice playback is unavailable. The response is shown on screen.") from exc
        return Response(audio, media_type="audio/wav", headers={"Cache-Control": "private, no-store"})

    @application.post(
        "/api/sessions/{session_id}/readback-finished",
        response_model=Snapshot,
        tags=["voice"],
    )
    async def readback_finished(
        session_id: str, body: ReadbackBody, request: Request
    ) -> Snapshot:
        """Mark server-composed readback playback as completed for the given quote version."""
        sessions: SessionManager = request.app.state.sessions
        try:
            snap = await sessions.mark_readback_finished(session_id, body.quote_version)
            if snap.readback_armed and snap.state == "AWAITING_CONFIRMATION":
                ack = (
                    "Approved! Aapka order place kar rahi hoon."
                    if snap.language == "hinglish"
                    else "Approved! Placing your order now."
                )
                request.app.state.speech.prefetch(ack, language=snap.language)
            return snap
        except SessionNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ApprovalConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @application.post(
        "/api/confirm/{session_id}", response_model=Snapshot, tags=["voice"]
    )
    async def confirm_order(
        session_id: str, body: ConfirmBody, request: Request
    ) -> Snapshot:
        """Confirm and execute pending quotes using a server-observed post-readback audio turn."""
        sessions: SessionManager = request.app.state.sessions
        try:
            return await sessions.confirm_session(
                session_id,
                quote_version=body.quote_version,
                approval_turn_id=body.approval_turn_id,
            )
        except SessionNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ApprovalConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @application.get(
        "/api/sessions/{session_id}", response_model=Snapshot, tags=["voice"]
    )
    async def get_session(session_id: str, request: Request) -> Snapshot:
        """Return the latest snapshot for a coordinator session."""
        sessions: SessionManager = request.app.state.sessions
        try:
            return await sessions.get_snapshot(session_id)
        except SessionNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @application.websocket("/ws/voice")
    async def ws_voice(
        websocket: WebSocket, session_id: Optional[str] = Query(default=None),
        push_to_talk: bool = Query(default=False),
        client_readback: bool = Query(default=False),
        async_confirm: bool = Query(default=False),
    ) -> None:
        """Bidirectional coordinator voice WebSocket endpoint."""
        await websocket.accept()
        sessions: SessionManager = websocket.app.state.sessions
        orchestrator: VoiceOrchestrator = websocket.app.state.orchestrator

        record = await sessions.create_session(
            session_id=session_id,
            mode="live" if orchestrator.live_available() else "fallback",
        )
        try:
            await orchestrator.run_ws_session(
                session_id=record.session_id,
                send_json=websocket.send_json,
                send_bytes=websocket.send_bytes,
                receive_ws=websocket.receive,
                push_to_talk=push_to_talk,
                client_readback=client_readback,
                async_confirm=async_confirm,
            )
        except WebSocketDisconnect:
            await sessions.disarm_readback(record.session_id)

    application.include_router(dashboard_router)
    application.mount("/", StaticFiles(directory=REPO_ROOT / "frontend", html=True), name="frontend")

    @application.middleware("http")
    async def log_timing_and_cache_headers(request: Request, call_next: Any) -> Response:
        started = time.perf_counter()
        resp = await call_next(request)
        elapsed_ms = round((time.perf_counter() - started) * 1000)
        path = request.url.path
        if path in {"/", "/dashboard/"} or path.endswith((".html", ".js", ".css")):
            resp.headers["Cache-Control"] = "no-cache"
        elif path.startswith("/api/"):
            resp.headers["X-Response-Time"] = f"{elapsed_ms}ms"
            logger.info("%s %s -> %s (%dms)", request.method, path, resp.status_code, elapsed_ms)
        return resp

    return application


app = create_app()
