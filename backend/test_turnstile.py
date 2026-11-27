"""Проверки API Turnstile с подменой Cloudflare и хранилища сессий."""

from urllib.parse import parse_qs

import httpx
import pytest
from fastapi.testclient import TestClient

import main
from backend import turnstile
from test_main import FakeAgent


@pytest.fixture
def turnstile_client(monkeypatch):
    monkeypatch.setenv("TURNSTILE_ENABLED", "true")
    monkeypatch.setenv("TURNSTILE_SITE_KEY", "public-key")
    monkeypatch.setenv("TURNSTILE_SECRET_KEY", "private-key")
    sessions = {}

    def claim(token, session):
        if token in sessions:
            return False
        sessions[token] = session
        return True

    monkeypatch.setattr(turnstile, "_claim_token", claim)
    monkeypatch.setattr(
        turnstile, "_has_session", lambda request: request.cookies.get(turnstile.COOKIE) in sessions.values()
    )
    calls = []
    result = {"success": True, "action": "chat"}

    def siteverify(request):
        assert str(request.url) == turnstile.SITEVERIFY_URL
        assert request.method == "POST"
        calls.append(parse_qs(request.content.decode()))
        if result.get("offline"):
            raise httpx.ReadTimeout("Cloudflare unavailable", request=request)
        return httpx.Response(200, json=result)

    async_client = httpx.AsyncClient
    monkeypatch.setattr(
        turnstile.httpx, "AsyncClient",
        lambda **kwargs: async_client(transport=httpx.MockTransport(siteverify), **kwargs),
    )
    with TestClient(main.app, base_url="https://assistant.test") as client:
        yield client, sessions, calls, result


@pytest.fixture(autouse=True)
def fake_agent(monkeypatch):
    monkeypatch.setattr(main, "AGENT", FakeAgent())
    monkeypatch.setattr(main, "_HISTORY", {})
    monkeypatch.setattr(main, "_CHAT_LOCKS", {})
    monkeypatch.setattr(turnstile, "initialize", lambda: None)


def test_chat_and_conversations_require_session(turnstile_client):
    client, _, calls, _ = turnstile_client
    status = client.get("/api/turnstile/status")
    assert status.json() == {"enabled": True, "verified": False, "siteKey": "public-key"}
    assert status.headers["Cache-Control"] == "no-store"
    assert client.post("/api/chat", json={"query": "тест"}).status_code == 401
    assert client.get("/api/conversations/test").status_code == 401
    assert client.delete("/api/conversations/test").status_code == 401
    assert client.post("/api/conversations/test/close").status_code == 401
    assert client.get("/api/health").status_code == 200
    assert main.AGENT.calls == []
    assert calls == []


def test_verified_chat_streams_until_session_expires(turnstile_client):
    client, sessions, calls, _ = turnstile_client
    response = client.post("/api/turnstile/verify", json={"token": "valid-token"})
    assert response.json() == {"verified": True}
    cookie = response.headers["set-cookie"]
    for attribute in ("HttpOnly", "Max-Age=7200", "Path=/api", "SameSite=strict", "Secure"):
        assert attribute in cookie
    assert calls == [{"secret": ["private-key"], "response": ["valid-token"]}]
    assert client.get("/api/turnstile/status").json()["verified"]
    chat = client.post("/api/chat", json={"query": "тест", "conversation_id": "tab-test-123"})
    assert chat.status_code == 200
    assert chat.headers["content-type"].startswith("text/event-stream")
    assert "тестовый ответ" in chat.text
    assert "[DONE]" in chat.text
    sessions.clear()
    assert client.post("/api/chat", json={"query": "тест"}).status_code == 401


def test_token_is_consumed_even_if_cloudflare_accepts_it_twice(turnstile_client):
    client, sessions, _, _ = turnstile_client
    assert client.post("/api/turnstile/verify", json={"token": "one-time"}).status_code == 200
    client.cookies.clear()
    replay = client.post("/api/turnstile/verify", json={"token": "one-time"})
    assert replay.status_code == 400
    assert "set-cookie" not in replay.headers
    assert not client.get("/api/turnstile/status").json()["verified"]
    assert len(sessions) == 1


@pytest.mark.parametrize("cloudflare_result, expected_status", [
    ({"success": False, "error-codes": ["timeout-or-duplicate"]}, 400),
    ({"success": True, "action": "other"}, 400),
    ({"success": False, "error-codes": ["internal-error"]}, 503),
    ({"offline": True}, 503),
])
def test_cloudflare_failure_preserves_gate_and_allows_retry(
    turnstile_client, cloudflare_result, expected_status,
):
    client, sessions, _, result = turnstile_client
    result.clear()
    result.update(cloudflare_result)
    failed = client.post("/api/turnstile/verify", json={"token": "first"})
    assert failed.status_code == expected_status
    assert "set-cookie" not in failed.headers
    assert not sessions
    result.clear()
    result.update(success=True, action="chat")
    assert client.post("/api/turnstile/verify", json={"token": "second"}).status_code == 200


def test_secure_cookie_behind_tls_proxy(turnstile_client):
    client, _, _, _ = turnstile_client
    response = client.post(
        "http://assistant.test/api/turnstile/verify",
        headers={"Origin": "https://assistant.test"},
        json={"token": "proxy-token"},
    )
    assert "Secure" in response.headers["set-cookie"]
    response = client.post("http://assistant.test/api/turnstile/verify", json={"token": "http-token"})
    assert "Secure" not in response.headers["set-cookie"]


def test_disabled_turnstile_skips_cloudflare_and_session(turnstile_client, monkeypatch):
    client, sessions, calls, _ = turnstile_client
    monkeypatch.setenv("TURNSTILE_ENABLED", "false")
    assert client.get("/api/turnstile/status").json() == {"enabled": False, "verified": True}
    response = client.post("/api/turnstile/verify", json={"token": "any-token"})
    assert "set-cookie" not in response.headers
    assert client.post("/api/chat", json={"query": "тест"}).status_code == 200
    assert not sessions
    assert not calls
