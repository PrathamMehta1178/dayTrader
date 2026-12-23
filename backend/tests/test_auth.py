"""Dashboard auth (#23): every /api route and the websocket need a session when a password is
set; cookie flags; expiry, tampering and logout; login throttling; origin (CSRF) checks; the
no-password local-only mode; and the `serve` refuse-to-start rule."""

from __future__ import annotations

import logging
import re

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker
from starlette.websockets import WebSocketDisconnect
from typer.testing import CliRunner

from daytrader import cli
from daytrader.api import auth as A
from daytrader.api import events
from daytrader.api.app import create_app
from daytrader.config import Settings
from daytrader.proposals.db import make_engine
from daytrader.proposals.models import Base

from .test_api import FakeBroker, new

PASSWORD = "correct horse battery"


@pytest.fixture
def sf():
    engine = make_engine("sqlite://")
    Base.metadata.create_all(engine)
    yield sessionmaker(engine, expire_on_commit=False)
    engine.dispose()


@pytest.fixture(autouse=True)
def clean_bus():
    events.bus.reset()
    yield
    events.bus.reset()


@pytest.fixture
def make_client(sf):
    clients = []

    def _make(password=PASSWORD, **kw):
        settings = Settings(_env_file=None, dashboard_password=password)
        app = create_app(settings, sf, poll_interval=None, trading_client_factory=FakeBroker)
        c = TestClient(app, **kw)
        c.__enter__()
        clients.append(c)
        return c

    yield _make
    for c in clients:
        c.__exit__(None, None, None)


@pytest.fixture
def client(make_client):
    return make_client()


def login(c, password=PASSWORD):
    return c.post("/api/auth/login", json={"password": password})


def concrete(path: str) -> str:
    return re.sub(r"\{([^}]+)\}", lambda m: "AAPL" if m.group(1) == "symbol" else "1", path)


def api_routes(app):
    """Every documented /api route (from the OpenAPI schema, so routers included later count)."""
    for path, ops in app.openapi()["paths"].items():
        if path.startswith("/api") and not path.startswith("/api/auth/"):
            for method in ops:
                yield method.upper(), concrete(path)


def test_every_api_route_needs_a_session(client, sf):
    new(sf)
    routes = list(api_routes(client.app))
    paths = {p for _, p in routes}
    # the routes this PR must cover, plus whatever else exists (new routes are covered by default)
    assert {"/api/health", "/api/proposals/1/approve", "/api/proposals/1/reject", "/api/positions/AAPL/close",
            "/api/journal", "/api/journal/stats", "/api/journal/1", "/api/journal/export.csv",
            "/api/health/broker"} <= paths  # fmt: skip
    for method, path in routes:
        r = client.request(method, path, json={})
        assert r.status_code == 401, (method, path, r.status_code)
        assert r.json() == {"detail": "login required"}
    assert client.get("/api/does-not-exist").status_code == 401  # unknown paths too: no route probing


def test_websocket_needs_a_session(client):
    with pytest.raises(WebSocketDisconnect) as e:
        with client.websocket_connect("/ws"):
            pass
    assert e.value.code == A.WS_UNAUTHORIZED
    assert login(client).status_code == 200
    with client.websocket_connect("/ws") as ws:
        assert ws.receive_json()["type"] == "hello"


def test_unauthenticated_approve_is_rejected_and_nothing_changes(client, sf):
    pid = new(sf)
    assert client.post(f"/api/proposals/{pid}/approve").status_code == 401
    login(client)
    d = client.get(f"/api/proposals/{pid}").json()
    assert d["status"] == "PROPOSED"
    r = client.post(f"/api/proposals/{pid}/approve", json={"note": "ok"})
    assert r.status_code == 200 and r.json()["status"] == "APPROVED"
    assert r.json()["audit"][-1]["actor"] == "trader"


def test_login_sets_a_strict_httponly_expiring_cookie(client):
    assert client.get("/api/auth/status").json() == {
        "auth_required": True, "authenticated": False, "local_only": False, "session_hours": 12.0,
    }  # fmt: skip
    r = login(client)
    assert r.status_code == 200 and r.json() == {"ok": True, "auth_required": True}
    cookie = r.headers["set-cookie"]
    assert cookie.startswith(f"{A.SESSION_COOKIE}=")
    low = cookie.lower()
    assert "httponly" in low and "samesite=strict" in low and "max-age=43200" in low and "path=/" in low
    assert "secure" not in low  # plain http on localhost: a Secure cookie would never be sent
    assert client.get("/api/auth/status").json()["authenticated"] is True
    assert client.get("/api/health").status_code == 200


def test_cookie_is_secure_over_https(make_client):
    c = make_client(base_url="https://testserver")
    assert "secure" in login(c).headers["set-cookie"].lower()


def test_wrong_password_is_401_and_throttled(client, caplog):
    caplog.set_level(logging.DEBUG)
    for _ in range(A.MAX_FAILURES):
        assert login(client, "wrong").status_code == 401
    assert login(client).status_code == 429  # even the right password, until the window passes
    assert PASSWORD not in caplog.text and "wrong" not in caplog.text.replace("wrong password", "")
    assert "set-cookie" not in login(client, "wrong").headers


def test_password_never_logged_on_success(client, caplog):
    caplog.set_level(logging.DEBUG)
    login(client)
    assert "event=login_ok" in caplog.text and PASSWORD not in caplog.text


def test_tampered_expired_and_logged_out_tokens(client):
    login(client)
    token = client.cookies[A.SESSION_COOKIE]
    exp, nonce, sig = token.split(".")
    for bad in (f"{int(exp) + 9999}.{nonce}.{sig}", f"{exp}.{nonce}.{'0' * len(sig)}", "garbage", ""):
        client.cookies.clear()
        client.cookies.set(A.SESSION_COOKIE, bad)
        assert client.get("/api/health").status_code == 401, bad
    client.cookies.clear()
    client.cookies.set(A.SESSION_COOKIE, token)
    assert client.get("/api/health").status_code == 200
    auth = client.app.state.auth
    real = auth.clock
    auth.clock = lambda: real() + auth.ttl_s + 1
    assert client.get("/api/health").status_code == 401  # expired
    auth.clock = real
    assert client.post("/api/auth/logout").status_code == 200
    client.cookies.clear()
    client.cookies.set(A.SESSION_COOKIE, token)  # a copied cookie is dead after logout
    assert client.get("/api/health").status_code == 401


def test_tokens_die_with_a_new_password_or_secret():
    a = A.Auth("pw", secret="s")
    t = a.issue()
    assert a.verify(t) and A.Auth("pw", secret="s").verify(t)  # SESSION_SECRET survives restarts
    assert not A.Auth("pw2", secret="s").verify(t)
    assert not A.Auth("pw", secret="other").verify(t)
    assert not A.Auth("pw").verify(t)  # no secret: random per process
    assert not A.Auth("").check_password("")  # no password: nothing to log in to


@pytest.mark.parametrize(
    ("headers", "ok"),
    [
        ({"Origin": "https://evil.example"}, False),
        ({"Origin": "null"}, False),
        ({"Sec-Fetch-Site": "cross-site"}, False),
        ({"Origin": "http://localhost:5173"}, True),  # Vite dev server proxy
        ({"Origin": "http://testserver"}, True),  # same origin as the API
        ({"Sec-Fetch-Site": "same-origin"}, True),
        ({}, True),  # not a browser (curl, scripts): the cookie still applies
    ],
)
def test_state_changing_requests_check_the_origin(client, sf, headers, ok):
    pid = new(sf)
    login(client)
    r = client.post(f"/api/proposals/{pid}/reject", json={"note": "x"}, headers=headers)
    assert (r.status_code == 200) is ok, r.text
    if not ok:
        assert r.status_code == 403
    # reads are not origin-checked (SameSite=Strict and CORS cover them)
    assert client.get("/api/health", headers=headers).status_code == 200


def test_login_and_websocket_check_the_origin(client):
    r = client.post("/api/auth/login", json={"password": PASSWORD}, headers={"Origin": "https://evil.example"})
    assert r.status_code == 403
    login(client)
    with pytest.raises(WebSocketDisconnect) as e:
        with client.websocket_connect("/ws", headers={"Origin": "https://evil.example"}):
            pass
    assert e.value.code == A.WS_FORBIDDEN


def test_dashboard_url_origin_is_allowed(sf):
    s = Settings(_env_file=None, dashboard_password=PASSWORD, dashboard_url="http://192.168.1.20:5173/")
    with TestClient(create_app(s, sf, poll_interval=None)) as c:
        login(c)
        pid = new(sf)
        r = c.post(f"/api/proposals/{pid}/reject", headers={"Origin": "http://192.168.1.20:5173"})
        assert r.status_code == 200


def test_no_password_means_local_only(make_client, sf):
    local = make_client(password="")
    assert local.get("/api/auth/status").json()["auth_required"] is False
    assert local.get("/api/health").json()["auth"] is False
    pid = new(sf)
    assert local.post(f"/api/proposals/{pid}/approve").status_code == 200
    with local.websocket_connect("/ws") as ws:
        assert ws.receive_json()["type"] == "hello"
    # a browser on another site still cannot drive the local API
    assert local.post(f"/api/proposals/{new(sf)}/reject", headers={"Origin": "https://evil.example"}).status_code == 403

    remote = make_client(password="", client=("192.168.1.50", 50000))
    r = remote.get("/api/health")
    assert r.status_code == 403 and "local access only" in r.json()["detail"]
    with pytest.raises(WebSocketDisconnect):
        with remote.websocket_connect("/ws"):
            pass
    # with a password, remote clients may log in
    lan = make_client(client=("192.168.1.50", 50000))
    assert login(lan).status_code == 200 and lan.get("/api/health").status_code == 200


@pytest.mark.parametrize(
    ("host", "password", "refused"),
    [("127.0.0.1", "", False), ("localhost", "", False), ("::1", "", False), ("127.0.1.1", "", False),
     ("0.0.0.0", "", True), ("192.168.1.5", "", True), ("::", "", True), ("0.0.0.0", "pw", False)],
)  # fmt: skip
def test_bind_error(host, password, refused):
    assert (A.bind_error(host, password) is not None) is refused


def test_serve_refuses_to_start_beyond_localhost_without_a_password(monkeypatch):
    import uvicorn

    started = []
    monkeypatch.setattr(uvicorn, "run", lambda *a, **k: started.append(k))
    monkeypatch.setattr(cli, "get_settings", lambda: Settings(_env_file=None, dashboard_password=""))
    r = CliRunner().invoke(cli.app, ["serve", "--host", "0.0.0.0"])
    assert r.exit_code == 2 and started == []
    assert "DASHBOARD_PASSWORD" in r.output

    r = CliRunner().invoke(cli.app, ["serve"])
    assert r.exit_code == 0 and started and started[0]["host"] == "127.0.0.1"
    assert "no auth" in r.output.lower()

    started.clear()
    monkeypatch.setattr(cli, "get_settings", lambda: Settings(_env_file=None, dashboard_password=PASSWORD))
    r = CliRunner().invoke(cli.app, ["serve", "--host", "0.0.0.0"])
    assert r.exit_code == 0 and started[0]["host"] == "0.0.0.0"
    assert PASSWORD not in r.output
