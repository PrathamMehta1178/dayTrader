"""Notifier: decides which proposal events become emails, de-duplicates them through the
notification log, rate-limits (overflow is folded into one digest), and sends the
end-of-day summary once per trading day.

It is driven by proposal state transitions as recorded in the audit log (see
daytrader/followup.py), never by execution code, so it works the same whoever moved
the proposal (dashboard, engine, order executor) and whichever process did it.
"""

from __future__ import annotations

import logging
import threading
import time as _time
from collections import deque
from collections.abc import Callable
from datetime import date, datetime, time, timezone
from typing import Any

from sqlalchemy.orm import Session

from .. import proposals as P
from ..dbutil import session_for
from ..explain.facts import NY
from . import emails as E
from .mailer import Mailer
from .store import NotificationLog, already, ensure_table
from .summary import eod_summary

log = logging.getLogger("daytrader.notify")


class Notifier:
    def __init__(
        self,
        mailer: Mailer,
        *,
        session_factory: Callable[[], Session] | None = None,
        dashboard_url: str = "http://localhost:5173",
        events: set[str] | frozenset[str] = frozenset({"PROPOSED", "FILLED", "CLOSED", "CANCELLED", "EXPIRED"}),
        shadow: bool = False,
        rate_limit: int = 8,
        rate_window_s: float = 600,
        eod_time: time | None = time(16, 10),
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
        monotonic: Callable[[], float] = _time.monotonic,
    ) -> None:
        self.mailer = mailer
        self.sf = session_factory
        self.dashboard_url = dashboard_url
        self.events = frozenset(s.strip().upper() for s in events if s.strip())
        self.shadow = shadow
        self.rate_limit = max(1, rate_limit)
        self.rate_window_s = rate_window_s
        self.eod_time = eod_time
        self.clock = clock
        self.monotonic = monotonic
        self._sent: deque[float] = deque()
        self._batch: list[E.Email] = []
        self._lock = threading.RLock()
        self._ready = False

    @classmethod
    def from_settings(cls, settings: Any = None, **kw: Any) -> Notifier:
        if settings is None:
            from ..config import get_settings

            settings = get_settings()
        hh, mm = (int(x) for x in settings.notify_eod_time.split(":"))
        return cls(
            Mailer.from_settings(settings),
            dashboard_url=settings.dashboard_url,
            events={s for s in settings.notify_events.split(",")},
            shadow=settings.notify_shadow,
            rate_limit=settings.notify_rate_limit,
            rate_window_s=settings.notify_rate_window_s,
            eod_time=time(hh, mm),
            **kw,
        )

    # ------------------------------------------------------------------ plumbing

    def _session(self):
        return session_for(self.sf)

    def _ensure(self, s: Session) -> None:
        if not self._ready:
            ensure_table(s.get_bind())
            self._ready = True

    def _record(self, email: E.Email, transport: str, detail: str | None = None) -> None:
        with self._session() as s:
            self._ensure(s)
            if not already(s, email.key):
                s.add(NotificationLog(
                    key=email.key, kind=email.kind, proposal_id=email.proposal_id, subject=email.subject,
                    transport=transport, detail=detail, at=self.clock(),
                ))

    def _room(self) -> bool:
        now = self.monotonic()
        while self._sent and now - self._sent[0] >= self.rate_window_s:
            self._sent.popleft()
        return len(self._sent) < self.rate_limit

    def _send_now(self, email: E.Email) -> str:
        self._sent.append(self.monotonic())
        try:
            where = self.mailer.send(email)
        except Exception as e:  # SMTP down / bad password: keep a copy, never crash the caller
            log.error("event=email_failed kind=%s key=%s error=%s: %s", email.kind, email.key, type(e).__name__, e)
            path = self.mailer.write_outbox(email, tag="-FAILED")
            self._record(email, "failed", f"{type(e).__name__}: {e}; copy at {path}")
            return "failed"
        transport = "smtp" if where == "smtp" else "outbox"
        self._record(email, transport, None if where == "smtp" else where)
        return transport

    def deliver(self, email: E.Email, *, force: bool = False) -> str:
        """Send unless already sent (by key). Over the rate limit the email joins the
        digest that flush() sends later. Returns smtp / outbox / failed / batched / duplicate."""
        with self._lock:
            if not force:
                with self._session() as s:
                    self._ensure(s)
                    if already(s, email.key) or any(b.key == email.key for b in self._batch):
                        return "duplicate"
            if not force and not self._room():
                self._batch.append(email)
                log.info("event=email_batched key=%s backlog=%s", email.key, len(self._batch))
                return "batched"
            return self._send_now(email)

    def flush(self) -> str | None:
        """Send the rate-limit backlog as one digest once there is room."""
        with self._lock:
            if not self._batch or not self._room():
                return None
            items, self._batch = self._batch, []
            if len(items) == 1:
                return self._send_now(items[0])
            digest = E.digest_email(items)
            where = self._send_now(digest)
            for i in items:  # so each one still counts as sent for de-duplication
                self._record(i, "batched", f"in digest ({where})")
            return where

    # ------------------------------------------------------------------ events

    def _load(self, proposal_id: int) -> dict | None:
        with self._session() as s:
            try:
                return P.get(proposal_id, session=s).to_dict()
            except P.ProposalNotFound:
                return None

    def on_created(self, proposal_id: int, *_: Any) -> str | None:
        """A proposal was created (and, normally, explained). Emails PROPOSED rows that are
        still pending, and SHADOW rows if enabled."""
        p = self._load(proposal_id)
        if p is None:
            return None
        created_as = (p.get("audit") or [{}])[0].get("to_status", p["status"])
        if created_as == "SHADOW":
            if not self.shadow:
                return None
        elif created_as != "PROPOSED" or "PROPOSED" not in self.events:
            return None
        elif p["status"] != "PROPOSED":
            log.info("event=email_skipped proposal_id=%s why='already %s'", proposal_id, p["status"])
            return None
        return self.deliver(E.proposal_email(p, self.dashboard_url))

    def on_transition(self, proposal_id: int, event: dict) -> str | None:
        """`event` is AuditEvent.to_dict() for a state change (from_status not None)."""
        to = event.get("to_status")
        if to not in self.events or to in ("PROPOSED", "SHADOW"):
            return None
        if event.get("from_status") == to:
            return None  # a note in the audit log (re-check, reconciliation, flatten), not a state change
        p = self._load(proposal_id)
        if p is None:
            return None
        if to == "EXPIRED" and not self._announced(p):
            return None  # expired before its new-proposal email went out: nothing to retract
        return self.deliver(E.event_email(p, event, self.dashboard_url))

    def _announced(self, p: dict) -> bool:
        with self._session() as s:
            self._ensure(s)
            return already(s, E.proposal_key(p))

    # ------------------------------------------------------------------ end of day

    def send_eod(self, day: date, *, force: bool = False, skip_empty: bool = True) -> str | None:
        with self._session() as s:
            summ = eod_summary(day, s)
        email = E.eod_email(summ, self.dashboard_url)
        if skip_empty and not summ["activity"] and not force:  # holiday / engine not running
            log.info("event=eod_skipped date=%s why='no activity'", day)
            self._record(email, "skipped", "no activity")
            return None
        return self.deliver(email, force=force)

    def tick(self, now: datetime | None = None) -> None:
        """Periodic housekeeping: flush the digest; send the EOD summary once it is time."""
        self.flush()
        if self.eod_time is None:
            return
        now_et = (now or self.clock()).astimezone(NY)
        if now_et.weekday() >= 5 or now_et.time() < self.eod_time:
            return
        with self._session() as s:
            self._ensure(s)
            done = already(s, f"eod:{now_et.date().isoformat()}")
        if not done:
            self.send_eod(now_et.date())

    def alert(self, key: str, subject: str, lines: list[str]) -> str:
        """An operations alert (#32/#33: a position that failed to flatten, a broker mismatch).
        Sent once per `key`, also across restarts; never batched into a digest."""
        email = E.alert_email(key, subject, lines, self.dashboard_url)
        with self._lock:
            with self._session() as s:
                self._ensure(s)
                if already(s, email.key):
                    return "duplicate"
            return self._send_now(email)

    def send_test(self) -> str:
        return self.deliver(E.test_email(self.mailer.transport), force=True)
