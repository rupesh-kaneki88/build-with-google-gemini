"""Coordinator access to the cross-session order dashboard and office profile config."""

import re
import secrets
import time
from typing import Literal, Optional

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field, PositiveInt, SecretStr

from backend.config import BudgetCaps
from backend.policy_engine import (
    ApprovalConflictError,
    SessionNotFoundError,
    Snapshot,
    is_detailed_office_address,
)

dashboard_router = APIRouter(prefix="/api/dashboard", tags=["dashboard"])
_COOKIE = "speakonce_coordinator"
_SESSION_SECONDS = 8 * 3600
_PRIVATE = {"Cache-Control": "private, no-store"}


class SignIn(BaseModel):
    password: SecretStr = Field(min_length=1, max_length=1024)


class OfficeProfileUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    office_name: str = Field(default="", max_length=120)
    office_location: str = Field(min_length=2, max_length=240)
    contact_phone: str = Field(min_length=1, max_length=40)
    approver_name: str = Field(default="Demo coordinator", min_length=1, max_length=100)
    cab_inr: PositiveInt = 1500
    meal_inr: PositiveInt = 3000
    per_head_inr: PositiveInt = 350


class RequestReview(BaseModel):
    model_config = ConfigDict(extra="forbid")

    quote_version: PositiveInt
    action: Literal["approve", "reject"]
    reason: Optional[str] = Field(default=None, max_length=240)


class MemoryDeleteRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    memory_key: str = Field(min_length=1, max_length=120)


def _require_dashboard_auth(request: Request) -> None:
    sessions = request.app.state.dashboard_sessions
    token = request.cookies.get(_COOKIE)
    if sessions.get(token, 0) <= time.monotonic():
        sessions.pop(token, None)
        raise HTTPException(401, "Sign in to view workspace orders.", headers=_PRIVATE)


def _office_payload(request: Request) -> dict:
    settings = request.app.state.settings
    profile = settings.coordinator_profile
    db = getattr(request.app.state, "db", None)
    return {
        "office_configured": bool(profile.office_configured and profile.contact_phone),
        "office_name": profile.office_name,
        "office_location": profile.office_location,
        "default_delivery_location": profile.default_delivery_location,
        "contact_phone": profile.contact_phone,
        "approver_name": profile.approver_name,
        "budget_caps": settings.budget_caps.model_dump(),
        "memories": db.list_memories_sync(limit=12) if db is not None else [],
    }


@dashboard_router.post("/login")
async def sign_in(body: SignIn, request: Request, response: Response) -> dict:
    password = request.app.state.settings.dashboard_password.get_secret_value()
    if not password:
        raise HTTPException(503, "Coordinator access has not been configured.", headers=_PRIVATE)
    if not secrets.compare_digest(body.password.get_secret_value().encode(), password.encode()):
        raise HTTPException(401, "The coordinator password is incorrect.", headers=_PRIVATE)
    sessions = request.app.state.dashboard_sessions
    now = time.monotonic()
    for key in [key for key, expires in sessions.items() if expires <= now]:
        del sessions[key]
    token = secrets.token_urlsafe(32)
    sessions[token] = now + _SESSION_SECONDS
    response.set_cookie(
        _COOKIE, token, max_age=_SESSION_SECONDS, httponly=True, samesite="strict",
        secure=request.url.scheme == "https", path="/api/dashboard",
    )
    response.headers.update(_PRIVATE)
    return {"signed_in": True}


@dashboard_router.post("/logout", status_code=204)
async def sign_out(request: Request) -> Response:
    request.app.state.dashboard_sessions.pop(request.cookies.get(_COOKIE), None)
    response = Response(status_code=204, headers=_PRIVATE)
    response.delete_cookie(_COOKIE, path="/api/dashboard", httponly=True, samesite="strict",
                           secure=request.url.scheme == "https")
    return response


@dashboard_router.get("/orders")
async def orders(request: Request, response: Response) -> dict:
    _require_dashboard_auth(request)
    response.headers.update(_PRIVATE)
    return await request.app.state.sessions.dashboard_orders()


@dashboard_router.post("/requests/{session_id}/decision", response_model=Snapshot)
async def review_request(
    session_id: str, body: RequestReview, request: Request, response: Response,
) -> Snapshot:
    _require_dashboard_auth(request)
    response.headers.update(_PRIVATE)
    reason = (body.reason or "").strip() if body.action == "reject" else ""
    try:
        return await request.app.state.sessions.review_request(
            session_id,
            quote_version=body.quote_version,
            action=body.action,
            reason=reason or None,
        )
    except SessionNotFoundError as exc:
        raise HTTPException(404, str(exc), headers=_PRIVATE) from exc
    except ApprovalConflictError as exc:
        raise HTTPException(409, str(exc), headers=_PRIVATE) from exc


@dashboard_router.get("/office")
async def get_office(request: Request, response: Response) -> dict:
    _require_dashboard_auth(request)
    response.headers.update(_PRIVATE)
    return _office_payload(request)


@dashboard_router.post("/memories/delete")
async def delete_memory(
    body: MemoryDeleteRequest, request: Request, response: Response
) -> dict:
    _require_dashboard_auth(request)
    db = getattr(request.app.state, "db", None)
    if db is not None:
        await db.delete_memory(body.memory_key)
    response.headers.update(_PRIVATE)
    return _office_payload(request)


@dashboard_router.post("/office")
async def save_office(
    body: OfficeProfileUpdate, request: Request, response: Response
) -> dict:
    _require_dashboard_auth(request)
    if not is_detailed_office_address(body.office_location):
        raise HTTPException(422, "Enter a full office address with a building or street and a locality.")
    phone = body.contact_phone.strip()
    if not re.fullmatch(r"(?:\+91[ -]?)?[0-9](?:[ -]?[0-9]){9}", phone):
        raise HTTPException(422, "Enter a 10-digit Indian contact number, optionally starting with +91.")
    db = getattr(request.app.state, "db", None)
    if db is not None:
        await db.save_office_config(
            office_name=body.office_name,
            office_location=body.office_location,
            contact_phone=body.contact_phone,
            approver_name=body.approver_name,
            cab_inr=body.cab_inr,
            meal_inr=body.meal_inr,
            per_head_inr=body.per_head_inr,
        )
    else:
        clean_name = body.office_name.strip()
        clean_addr = body.office_location.strip()
        settings = request.app.state.settings
        settings.coordinator_profile.office_configured = True
        settings.coordinator_profile.office_name = clean_name
        settings.coordinator_profile.office_location = clean_addr
        settings.coordinator_profile.default_delivery_location = (
            f"{clean_name}, {clean_addr}" if clean_name else clean_addr
        )
        settings.coordinator_profile.contact_phone = body.contact_phone.strip()
        settings.coordinator_profile.approver_name = body.approver_name.strip() or "Demo coordinator"
        settings.budget_caps = BudgetCaps(
            cab_inr=body.cab_inr, meal_inr=body.meal_inr, per_head_inr=body.per_head_inr
        )
    response.headers.update(_PRIVATE)
    return _office_payload(request)
