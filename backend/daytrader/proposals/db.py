"""Engine/session helpers. One process-wide engine, configured by `init_db()`."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from sqlalchemy import Connection, Engine, create_engine, event
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from .models import Base

_engine: Engine | None = None
_Session: sessionmaker[Session] | None = None


def make_engine(url: str) -> Engine:
    kwargs: dict = {}
    if url.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False}
        if url in ("sqlite://", "sqlite:///:memory:"):
            # one shared connection so every session sees the same in-memory DB
            kwargs["poolclass"] = StaticPool
    engine = create_engine(url, **kwargs)
    if url.startswith("sqlite"):

        @event.listens_for(engine, "connect")
        def _fk_on(dbapi_conn, _):
            dbapi_conn.execute("PRAGMA foreign_keys=ON")

    return engine


_AUDIT_TRIGGERS = {
    f"audit_events_no_{op.lower()}": f"BEFORE {op} ON audit_events BEGIN "
    "SELECT RAISE(ABORT, 'audit_events is append-only'); END"
    for op in ("UPDATE", "DELETE")
}


@event.listens_for(Base.metadata, "after_create")
def protect_audit_log(_target, conn: Connection, **_kw) -> None:
    """Make SQLite itself refuse to change or delete audit events, whatever code asks. Runs on
    every create_all, so databases made before this get it too."""
    if conn.dialect.name == "sqlite":
        for name, body in _AUDIT_TRIGGERS.items():
            conn.exec_driver_sql(f"CREATE TRIGGER IF NOT EXISTS {name} {body}")


@contextmanager
def demo_rewrite(conn: Connection) -> Iterator[None]:
    """For the demo scripts only: allow audit rows to be removed inside this block."""
    for name in _AUDIT_TRIGGERS:
        conn.exec_driver_sql(f"DROP TRIGGER IF EXISTS {name}")
    try:
        yield
    finally:
        protect_audit_log(None, conn)


def init_db(url: str | None = None) -> Engine:
    """Configure the global engine (default: settings.database_url) and create tables."""
    global _engine, _Session
    if url is None:
        from ..config import get_settings

        url = get_settings().database_url
    if _engine is not None:
        _engine.dispose()
    _engine = make_engine(url)
    _Session = sessionmaker(_engine, expire_on_commit=False)
    Base.metadata.create_all(_engine)
    return _engine


def get_engine() -> Engine:
    if _engine is None:
        init_db()
    assert _engine is not None
    return _engine


@contextmanager
def session_scope(session: Session | None = None) -> Iterator[Session]:
    """Use the caller's session if given (caller owns commit), else open one that
    commits on success and rolls back on error."""
    if session is not None:
        yield session
        return
    get_engine()
    assert _Session is not None
    s = _Session()
    try:
        yield s
        s.commit()
    except BaseException:
        s.rollback()
        raise
    finally:
        s.close()
