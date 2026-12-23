"""Request dependencies: DB session, actor/auth hook, clock."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import datetime, timezone

from fastapi import HTTPException, Request
from sqlalchemy.orm import Session


def get_session(request: Request) -> Iterator[Session]:
    """One session per request. Handlers commit explicitly after a state change."""
    s: Session = request.app.state.session_factory()
    try:
        yield s
    except BaseException:
        s.rollback()
        raise
    finally:
        s.close()


def current_actor(request: Request) -> str:
    """Who is acting (#23). `auth.AuthMiddleware` checks the session cookie on every /api route
    and sets request.state.actor; with DASHBOARD_PASSWORD unset (local-only access) the actor
    is "trader". Raises 401 if a password is set and the request has no valid session (defense
    in depth: the middleware already refuses those)."""
    auth = getattr(request.app.state, "auth", None)
    actor = getattr(request.state, "actor", None)
    if auth is not None and auth.required and not actor:
        raise HTTPException(401, "login required")
    return actor or "trader"


def now(request: Request) -> datetime:
    clock = getattr(request.app.state, "clock", None)
    return clock() if clock else datetime.now(timezone.utc)
