"""FastAPI app: REST for the dashboard plus a websocket that pushes proposal events.

    uv run daytrader serve            # 127.0.0.1:8000

`create_app()` takes injectable pieces so tests run against in-memory SQLite and a fake
broker with no network.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import Callable, Sequence
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session, sessionmaker

from .. import proposals as P
from ..config import Settings, get_settings
from ..journal.outcomes import OutcomeLabeler
from ..proposals.models import AuditEvent, Base, Proposal
from . import events
from .auth import Auth, AuthMiddleware, origin_of
from .auth import router as auth_router
from .routes_broker import router as broker_router
from .routes_journal import router as journal_router
from .routes_ops import router as ops_router
from .routes_proposals import router as proposals_router
from .schemas import Health

log = logging.getLogger(__name__)

DEV_ORIGINS = ["http://localhost:5173", "http://127.0.0.1:5173"]


def _default_session_factory(settings: Settings) -> sessionmaker[Session]:
    from ..proposals.db import make_engine

    engine = make_engine(settings.database_url)
    Base.metadata.create_all(engine)
    return sessionmaker(engine, expire_on_commit=False)


def _default_trading_client():
    from ..broker import get_trading_client

    return get_trading_client()


def _default_bars_loader(symbol, start, end, feed="sip"):
    from ..data.historical import get_bars

    return get_bars(symbol, start, end, feed=feed)


class DbPoller:
    """Finds proposal changes written by another process (the engine) via new audit
    events and publishes them. Also moves stale PROPOSED proposals to EXPIRED so the
    feed is right even when no engine is running. In-process publishes of the same
    change are de-duplicated by the bus."""

    def __init__(self, session_factory: sessionmaker[Session], expire: bool = True):
        self.sf = session_factory
        self.expire = expire
        self.last_audit_id = 0

    def prime(self) -> None:
        with self.sf() as s:
            self.last_audit_id = s.scalar(select(func.max(AuditEvent.id))) or 0

    def tick(self) -> int:
        """One poll. Returns how many events were published."""
        with self.sf() as s:
            if self.expire:
                try:
                    P.expire_stale(datetime.now(timezone.utc), session=s)
                    s.commit()
                except Exception:  # never let housekeeping kill the poller
                    s.rollback()
                    log.exception("expire_stale failed")
            rows = s.execute(
                select(AuditEvent.id, AuditEvent.proposal_id, AuditEvent.from_status)
                .where(AuditEvent.id > self.last_audit_id)
                .order_by(AuditEvent.id)
            ).all()
            if not rows:
                return 0
            self.last_audit_id = rows[-1].id
            created = {r.proposal_id for r in rows if r.from_status is None}
            pids = list(dict.fromkeys(r.proposal_id for r in rows))
            n = 0
            for p in s.scalars(select(Proposal).where(Proposal.id.in_(pids))).all():
                if events.publish(events.proposal_event(p, created=p.id in created)):
                    n += 1
            return n


def create_app(
    settings: Settings | None = None,
    session_factory: sessionmaker[Session] | None = None,
    *,
    trading_client_factory: Callable[[], Any] | None = None,
    bars_loader: Callable[..., Any] | None = None,
    on_approved: Callable[[int], Any] | None = None,
    revalidator: Callable[..., Any] | None = None,
    background: Sequence[tuple[float, Callable[[], Any]]] = (),
    poll_interval: float | None = 2.0,
    cors_origins: list[str] | None = None,
    clock: Callable[[], datetime] | None = None,
    followup: bool | None = None,
) -> FastAPI:
    """Build the app.

    on_approved: hook called with the proposal id after a successful approval (runs
    after the response). Order execution (#28) plugs in here; default: nothing.
    revalidator: approval re-check (#27), `execution.revalidate.Revalidator`; called
    before PROPOSED -> APPROVED. Default None: no re-check (tests, offline use).
    background: (interval_seconds, fn) pairs run in a thread every interval while the
    app is up, e.g. the order sync and the halt watcher.
    poll_interval: seconds between DB polls for out-of-process changes; None disables.
    followup: run explanations + email alerts (daytrader.followup) in this process.
    Default: on for the real app (no injected session_factory) when EXPLAIN_ENABLED or
    NOTIFY_ENABLED; off for tests.
    """
    settings = settings or get_settings()
    if followup is None:
        followup = session_factory is None and (settings.explain_enabled or settings.notify_enabled)
    session_factory = session_factory or _default_session_factory(settings)
    poller = DbPoller(session_factory)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        task = None
        extra: list[asyncio.Task] = []
        for interval, fn in background:

            async def run(interval=interval, fn=fn):
                while True:
                    await asyncio.sleep(interval)
                    try:
                        await asyncio.to_thread(fn)
                    except Exception:
                        log.exception("background task %s failed", getattr(fn, "__qualname__", fn))

            extra.append(asyncio.create_task(run()))
        if poll_interval:
            await asyncio.to_thread(poller.prime)

            async def loop():
                while True:
                    await asyncio.sleep(poll_interval)
                    try:
                        await asyncio.to_thread(poller.tick)
                    except Exception:
                        log.exception("db poll failed")

            task = asyncio.create_task(loop())
        fu = None
        if followup:
            from ..followup import Followup

            try:
                fu = await asyncio.to_thread(lambda: Followup.from_settings(settings, session_factory).start())
            except Exception:  # alerts are optional: never stop the API from starting
                log.exception("followup (explain/alerts) failed to start")
        app.state.followup = fu
        try:
            yield
        finally:
            if fu is not None:
                await asyncio.to_thread(fu.stop)
            for t in [task, *extra]:
                if t:
                    t.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await t

    app = FastAPI(title="dayTrader API", version="0.1.0", lifespan=lifespan)
    app.state.settings = settings
    app.state.session_factory = session_factory
    app.state.trading_client_factory = trading_client_factory or _default_trading_client
    app.state.bars_loader = bars_loader or _default_bars_loader
    app.state.on_approved = on_approved
    app.state.revalidator = revalidator
    app.state.clock = clock
    app.state.poller = poller
    # hypothetical outcomes for the journal (#34), computed in background tasks
    app.state.labeler = OutcomeLabeler(session_factory, lambda *a, **k: app.state.bars_loader(*a, **k), clock=clock)

    # auth (#23): every /api route but /api/auth/* and the websocket. Added before CORS so
    # CORS stays outermost (preflights and 401s get CORS headers).
    origins = cors_origins if cors_origins is not None else DEV_ORIGINS
    app.state.auth = Auth.from_settings(settings)
    if not app.state.auth.required:
        log.warning("DASHBOARD_PASSWORD is not set: no auth, the API only answers local clients")
    app.add_middleware(
        AuthMiddleware, auth=app.state.auth, allowed_origins=[*origins, origin_of(settings.dashboard_url) or ""]
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/health", response_model=Health, tags=["meta"])
    def health(request: Request) -> dict:
        db = "ok"
        try:
            with session_factory() as s:
                s.execute(text("SELECT 1"))
        except Exception:
            log.exception("event=health_db_error")  # details stay in the log
            db = "error"
        return {
            "status": "ok" if db == "ok" else "degraded",
            "time": datetime.now(timezone.utc).isoformat(),
            "paper_only": True,
            "db": db,
            "broker_configured": bool(settings.alpaca_api_key),
            "ws_clients": events.bus.subscriber_count,
            "auth": request.app.state.auth.required,
        }

    app.include_router(auth_router)
    app.include_router(proposals_router)
    app.include_router(broker_router)
    app.include_router(journal_router)
    app.include_router(ops_router)

    @app.websocket("/ws")
    async def ws(websocket: WebSocket) -> None:
        # auth (#23): AuthMiddleware has checked the origin and session cookie before this runs
        await websocket.accept()
        q = events.bus.subscribe()
        try:
            await websocket.send_json({"type": "hello", "at": datetime.now(timezone.utc).isoformat()})
            recv = asyncio.create_task(websocket.receive_text())
            while True:
                get = asyncio.create_task(q.get())
                done, _ = await asyncio.wait({recv, get}, return_when=asyncio.FIRST_COMPLETED)
                if get in done:
                    await websocket.send_json(get.result())
                else:
                    get.cancel()
                if recv in done:
                    msg = recv.result()  # raises WebSocketDisconnect on close
                    if msg == "ping":
                        await websocket.send_json({"type": "pong", "at": datetime.now(timezone.utc).isoformat()})
                    recv = asyncio.create_task(websocket.receive_text())
        except WebSocketDisconnect:
            pass
        finally:
            events.bus.unsubscribe(q)
            for t in (locals().get("recv"), locals().get("get")):
                if t is not None and not t.done():
                    t.cancel()

    return app
