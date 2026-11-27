"""Проверка Turnstile и двухчасовая сессия доступа к чату."""

import asyncio
import hashlib
import os
import secrets

import httpx
from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, Field
from sqlalchemy import text

from database.connection import engine

COOKIE = "assistant_session"
SESSION_TTL = 2 * 60 * 60
SITEVERIFY_URL = "https://challenges.cloudflare.com/turnstile/v0/siteverify"
ACTION = "chat"

router = APIRouter(prefix="/api/turnstile")


class Challenge(BaseModel):
    token: str = Field(min_length=1, max_length=2048)


def enabled() -> bool:
    value = os.getenv("TURNSTILE_ENABLED", "false").strip().lower()
    if value not in {"true", "false"}:
        raise RuntimeError("TURNSTILE_ENABLED должен быть true или false")
    return value == "true"


def initialize() -> None:
    if not enabled():
        return
    if not all(os.getenv(key, "").strip() for key in ("TURNSTILE_SITE_KEY", "TURNSTILE_SECRET_KEY")):
        raise RuntimeError("Для Turnstile задайте TURNSTILE_SITE_KEY и TURNSTILE_SECRET_KEY")
    with engine.begin() as connection:
        connection.execute(text("SELECT pg_advisory_xact_lock(7348201602)"))
        connection.execute(text("""
            CREATE TABLE IF NOT EXISTS turnstile_sessions (
                token_hash BYTEA PRIMARY KEY,
                session_hash BYTEA NOT NULL UNIQUE,
                expires_at TIMESTAMPTZ NOT NULL
            )
        """))
        connection.execute(text("""
            CREATE INDEX IF NOT EXISTS turnstile_sessions_expiry ON turnstile_sessions (expires_at)
        """))


def _digest(value: str) -> bytes:
    return hashlib.sha256(value.encode()).digest()


def _has_session(request: Request) -> bool:
    session = request.cookies.get(COOKIE)
    if not session or len(session) != 43:
        return False
    with engine.connect() as connection:
        return connection.execute(text("""
            SELECT 1 FROM turnstile_sessions
            WHERE session_hash = :session AND expires_at > CURRENT_TIMESTAMP
        """), {"session": _digest(session)}).scalar() is not None


def _claim_token(token: str, session: str) -> bool:
    # Уникальность token_hash защищает от параллельного погашения и переживает перезапуски.
    with engine.begin() as connection:
        connection.execute(text("DELETE FROM turnstile_sessions WHERE expires_at <= CURRENT_TIMESTAMP"))
        return connection.execute(text("""
            INSERT INTO turnstile_sessions (token_hash, session_hash, expires_at)
            VALUES (:token, :session, CURRENT_TIMESTAMP + :ttl * INTERVAL '1 second')
            ON CONFLICT (token_hash) DO NOTHING
            RETURNING 1
        """), {"token": _digest(token), "session": _digest(session), "ttl": SESSION_TTL}).scalar() == 1


def require_session(request: Request) -> None:
    if enabled() and not _has_session(request):
        raise HTTPException(status_code=401, detail="Пройдите проверку Turnstile для доступа к чату")


@router.get("/status")
def status(request: Request, response: Response) -> dict:
    response.headers["Cache-Control"] = "no-store"
    if not enabled():
        return {"enabled": False, "verified": True}
    return {
        "enabled": True,
        "verified": _has_session(request),
        "siteKey": os.environ["TURNSTILE_SITE_KEY"].strip(),
    }


async def _siteverify(token: str) -> bool:
    unavailable = "Не удалось связаться с Cloudflare. Повторите проверку."
    try:
        async with httpx.AsyncClient(timeout=5) as client:
            response = await client.post(
                SITEVERIFY_URL,
                data={"secret": os.environ["TURNSTILE_SECRET_KEY"].strip(), "response": token},
            )
            response.raise_for_status()
            result = response.json()
    except (httpx.HTTPError, ValueError) as exc:
        raise HTTPException(status_code=503, detail=unavailable) from exc
    if not isinstance(result, dict) or not isinstance(result.get("success"), bool):
        raise HTTPException(status_code=503, detail=unavailable)
    codes = result.get("error-codes") or []
    if not isinstance(codes, list) or any(
        code in codes for code in ("internal-error", "missing-input-secret", "invalid-input-secret")
    ):
        raise HTTPException(status_code=503, detail=unavailable)
    return result["success"] and result.get("action") == ACTION


@router.post("/verify")
async def verify(challenge: Challenge, request: Request, response: Response) -> dict:
    response.headers["Cache-Control"] = "no-store"
    if not enabled():
        return {"verified": True}
    if not await _siteverify(challenge.token):
        raise HTTPException(status_code=400, detail="Проверка отклонена или устарела. Попробуйте ещё раз.")

    session = secrets.token_urlsafe(32)
    if not await asyncio.to_thread(_claim_token, challenge.token, session):
        raise HTTPException(status_code=400, detail="Проверка уже использована. Попробуйте ещё раз.")

    # При завершении TLS перед Nginx браузер всё равно передаёт HTTPS Origin.
    secure = request.url.scheme == "https" or request.headers.get("origin", "").startswith("https://")
    response.set_cookie(
        COOKIE, session, max_age=SESSION_TTL, httponly=True, samesite="strict",
        secure=secure, path="/api",
    )
    return {"verified": True}
