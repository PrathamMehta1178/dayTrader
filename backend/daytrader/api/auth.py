"""Single-user dashboard auth (#23).

- The password comes from `.env` (DASHBOARD_PASSWORD). Without one, auth is off and the API
  only answers clients on this machine (loopback); `daytrader serve` refuses to bind beyond
  localhost (see `bind_error`).
- POST /api/auth/login checks the password (constant-time compare of SHA-256 digests) and sets
  an HttpOnly, SameSite=Strict session cookie: `<expiry>.<nonce>.<HMAC-SHA256>`, signed with a
  key derived from SESSION_SECRET (random per process when unset: sessions end on restart) and
  the password (changing the password ends every session). Expires after SESSION_HOURS.
- `AuthMiddleware` guards every /api route (except /api/auth/*) and the /ws websocket, so new
  routes are covered without opting in.
- CSRF / cross-site websocket hijacking: besides SameSite=Strict, every state-changing request
  (POST/PUT/PATCH/DELETE) and every websocket handshake must come from an allowed origin: a
  browser's Origin header must be the API's own host, a dashboard origin (Vite dev server,
  DASHBOARD_URL) or a configured CORS origin; a request with Sec-Fetch-Site cross-site/same-site
  and no allowed Origin is refused. Requests with neither header are not from a browser (curl,
  tests) and still need the cookie.
- Failed logins are throttled per client address. The password is never logged.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import os
import secrets
import threading
import time
from collections.abc import Callable, Iterable
from urllib.parse import urlsplit

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, Field
from starlette.datastructures import Headers
from starlette.requests import cookie_parser
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send
from starlette.websockets import WebSocketClose

log = logging.getLogger(__name__)

SESSION_COOKIE = "daytrader_session"
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost", "::ffff:127.0.0.1"})
# Starlette's TestClient reports this as the client address; it cannot come off a network socket.
LOCAL_CLIENTS = LOOPBACK_HOSTS | {"testclient"}
SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
PUBLIC_PREFIX = "/api/auth/"
MAX_FAILURES = 5
FAILURE_WINDOW_S = 300.0
WS_UNAUTHORIZED = 4401
WS_FORBIDDEN = 4403


def is_loopback(host: str | None) -> bool:
    if not host:
        return False
    h = host.strip("[]").lower()
    return h in LOOPBACK_HOSTS or h.startswith("127.")


def bind_error(host: str, password: str) -> str | None:
    """Why `serve` must not start: binding beyond localhost without DASHBOARD_PASSWORD."""
    if password or is_loopback(host):
        return None
    return (
        f"Refusing to bind to {host} without a dashboard password: anyone on the network could "
        "approve trades. Set DASHBOARD_PASSWORD in .env, or bind to 127.0.0.1."
    )


def origin_of(url: str) -> str | None:
    p = urlsplit(url)
    return f"{p.scheme}://{p.netloc}" if p.scheme and p.netloc else None


def _slow_hash(password: str, salt: bytes) -> bytes:
    """scrypt: slow on purpose, so guessing passwords is expensive."""
    return hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1, dklen=32)


class Auth:
    """Password check, signed session tokens, logout revocation and login throttling."""

    def __init__(
        self,
        password: str = "",
        secret: str = "",
        ttl_hours: float = 12.0,
        clock: Callable[[], float] = time.time,
    ):
        self.required = bool(password)
        self.ttl_s = int(ttl_hours * 3600)
        self.clock = clock
        base = hashlib.sha256(secret.encode()).digest() if secret else os.urandom(32)
        # nothing here is stored on disk; with SESSION_SECRET set, the key is the same after a restart
        self._key = _slow_hash(password, b"daytrader-session|" + base) if password else base
        self._salt = os.urandom(16)
        self._pw = _slow_hash(password, self._salt) if password else b""
        self._lock = threading.Lock()
        self._revoked: dict[str, int] = {}  # nonce -> expiry
        self._failures: dict[str, list[float]] = {}

    @classmethod
    def from_settings(cls, settings) -> Auth:
        return cls(
            getattr(settings, "dashboard_password", "") or "",
            getattr(settings, "session_secret", "") or "",
            float(getattr(settings, "session_hours", 12.0) or 12.0),
        )

    # -- password
    def check_password(self, password: str) -> bool:
        return self.required and hmac.compare_digest(_slow_hash(password, self._salt), self._pw)

    # -- tokens
    def _sign(self, payload: str) -> str:
        return hmac.new(self._key, payload.encode(), hashlib.sha256).hexdigest()

    def issue(self) -> str:
        exp = int(self.clock()) + self.ttl_s
        payload = f"{exp}.{secrets.token_urlsafe(16)}"
        return f"{payload}.{self._sign(payload)}"

    def verify(self, token: str | None) -> bool:
        if not token or token.count(".") != 2:
            return False
        exp_s, nonce, sig = token.split(".")
        if not hmac.compare_digest(sig, self._sign(f"{exp_s}.{nonce}")):
            return False
        try:
            exp = int(exp_s)
        except ValueError:
            return False
        if exp <= self.clock():
            return False
        with self._lock:
            return nonce not in self._revoked

    def revoke(self, token: str | None) -> None:
        if not self.verify(token):
            return
        assert token is not None
        exp_s, nonce, _ = token.split(".")
        now = self.clock()
        with self._lock:
            self._revoked = {n: e for n, e in self._revoked.items() if e > now}
            self._revoked[nonce] = int(exp_s)

    # -- throttling
    def throttled(self, client: str) -> bool:
        now = self.clock()
        with self._lock:
            recent = [t for t in self._failures.get(client, []) if now - t < FAILURE_WINDOW_S]
            self._failures[client] = recent
            return len(recent) >= MAX_FAILURES

    def record_failure(self, client: str) -> None:
        with self._lock:
            self._failures.setdefault(client, []).append(self.clock())

    def clear_failures(self, client: str) -> None:
        with self._lock:
            self._failures.pop(client, None)


class AuthMiddleware:
    """Pure ASGI middleware (works for HTTP and websockets alike)."""

    def __init__(self, app: ASGIApp, auth: Auth, allowed_origins: Iterable[str] = ()):
        self.app = app
        self.auth = auth
        self.allowed = {o.rstrip("/") for o in allowed_origins if o}

    def origin_ok(self, headers: Headers) -> bool:
        origin = headers.get("origin")
        if origin is None:
            return headers.get("sec-fetch-site") in (None, "same-origin", "none")
        origin = origin.rstrip("/")
        if origin in self.allowed:
            return True
        return origin != "null" and urlsplit(origin).netloc == headers.get("host")

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        kind = scope["type"]
        path = scope.get("path", "")
        if kind not in ("http", "websocket") or not (path.startswith("/api/") or path == "/api" or path == "/ws"):
            await self.app(scope, receive, send)
            return
        headers = Headers(scope=scope)
        ws = kind == "websocket"
        if (ws or scope.get("method", "GET") not in SAFE_METHODS) and not self.origin_ok(headers):
            log.warning("event=origin_refused path=%s origin=%s", path, headers.get("origin"))
            await self._deny(scope, receive, send, 403, "cross-origin request refused")
            return
        if path.startswith(PUBLIC_PREFIX):
            await self.app(scope, receive, send)
            return
        if not self.auth.required:
            client = (scope.get("client") or (None,))[0]
            if client is not None and client not in LOCAL_CLIENTS and not is_loopback(client):
                await self._deny(scope, receive, send, 403, "no DASHBOARD_PASSWORD set: local access only")
                return
        else:
            token = cookie_parser(headers.get("cookie", "")).get(SESSION_COOKIE)
            if not self.auth.verify(token):
                await self._deny(scope, receive, send, 401, "login required")
                return
        scope.setdefault("state", {})["actor"] = "trader"
        await self.app(scope, receive, send)

    @staticmethod
    async def _deny(scope: Scope, receive: Receive, send: Send, status: int, msg: str) -> None:
        if scope["type"] == "websocket":
            await WebSocketClose(code=WS_UNAUTHORIZED if status == 401 else WS_FORBIDDEN, reason=msg)(scope, receive, send)
        else:
            await JSONResponse({"detail": msg}, status_code=status)(scope, receive, send)


# ---------------------------------------------------------------- routes

router = APIRouter(prefix="/api/auth", tags=["auth"])


class Login(BaseModel):
    password: str = Field(min_length=1, max_length=1024)


def _auth(request: Request) -> Auth:
    return request.app.state.auth


def _client(request: Request) -> str:
    return request.client.host if request.client else "unknown"


def _authenticated(request: Request, auth: Auth) -> bool:
    return not auth.required or auth.verify(request.cookies.get(SESSION_COOKIE))


@router.get("/status")
def status(request: Request) -> dict:
    """Public: whether a login is needed and whether this browser has a valid session."""
    auth = _auth(request)
    return {
        "auth_required": auth.required,
        "authenticated": _authenticated(request, auth),
        "local_only": not auth.required,
        "session_hours": auth.ttl_s / 3600,
    }


@router.post("/login")
def login(body: Login, request: Request, response: Response) -> dict:
    auth = _auth(request)
    client = _client(request)
    if not auth.required:
        return {"ok": True, "auth_required": False}
    if auth.throttled(client):
        log.warning("event=login_throttled client=%s", client)
        raise HTTPException(429, "too many failed logins; wait a few minutes")
    if not auth.check_password(body.password):
        auth.record_failure(client)
        log.warning("event=login_failed client=%s", client)
        raise HTTPException(401, "wrong password")
    auth.clear_failures(client)
    response.set_cookie(
        SESSION_COOKIE,
        auth.issue(),
        max_age=auth.ttl_s,
        path="/",
        httponly=True,
        samesite="strict",
        secure=request.url.scheme == "https",
    )
    log.info("event=login_ok client=%s", client)
    return {"ok": True, "auth_required": True}


@router.post("/logout")
def logout(request: Request, response: Response) -> dict:
    auth = _auth(request)
    auth.revoke(request.cookies.get(SESSION_COOKIE))
    response.delete_cookie(SESSION_COOKIE, path="/", httponly=True, samesite="strict")
    return {"ok": True}
