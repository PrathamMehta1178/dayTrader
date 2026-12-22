"""Request dependencies: DB session, actor/auth hook, clock."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import datetime, timezone

from fastapi import Request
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
    """Auth hook (#23). Today: no auth, every caller is "trader". To add auth, replace
    this dependency (app.dependency_overrides or edit here) with one that validates the
    session cookie/token and raises 401; approve/reject already depend on it."""
    return "trader"


def now(request: Request) -> datetime:
    clock = getattr(request.app.state, "clock", None)
    return clock() if clock else datetime.now(timezone.utc)
