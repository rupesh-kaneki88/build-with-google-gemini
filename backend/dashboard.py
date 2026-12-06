"""Coordinator access to the cross-session order dashboard."""

import secrets
import time

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, Field, SecretStr

dashboard_router = APIRouter(prefix="/api/dashboard", tags=["dashboard"])
_COOKIE = "speakonce_coordinator"
_SESSION_SECONDS = 8 * 3600
_PRIVATE = {"Cache-Control": "private, no-store"}


class SignIn(BaseModel):
    password: SecretStr = Field(min_length=1, max_length=1024)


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
    sessions = request.app.state.dashboard_sessions
    token = request.cookies.get(_COOKIE)
    if sessions.get(token, 0) <= time.monotonic():
        sessions.pop(token, None)
        raise HTTPException(401, "Sign in to view workspace orders.", headers=_PRIVATE)
    response.headers.update(_PRIVATE)
    return await request.app.state.sessions.dashboard_orders()
