"""Follow-up work after the engine: explanations and email alerts.

One background thread follows the audit log (every proposal creation and state change
writes an AuditEvent, whichever process made it) and:

    created PROPOSED / SHADOW  -> explainer queue (PROPOSED first); for PROPOSED, the
                                  new-proposal email goes out once the explanation is
                                  written, or after `email_wait_s` (default 0: right
                                  away) with the template explanation
    any other transition       -> notifier (filled / closed / cancelled / expired emails)
    every tick                 -> notifier.tick(): digest flush, end-of-day summary

It runs inside `daytrader serve` (so rationale updates reach the dashboard websocket) or
standalone via `daytrader alerts`. Run only one of them per database: both would explain
(and email) the same proposals. It never touches execution code and never blocks the
engine: explanations go through a queue and Ollama trouble falls back to the template.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from .dbutil import session_for
from .proposals.models import AuditEvent, Proposal

log = logging.getLogger("daytrader.followup")

BACKFILL_HOURS = 24
BACKFILL_MAX = 50


class Followup:
    def __init__(
        self,
        *,
        explainer: Any = None,  # explain.ExplainWorker
        notifier: Any = None,  # notify.Notifier
        session_factory: Callable[[], Session] | None = None,
        interval: float = 2.0,
        email_wait_s: float = 0.0,
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    ) -> None:
        self.explainer = explainer
        self.notifier = notifier
        self.sf = session_factory
        self.interval = interval
        self.email_wait_s = email_wait_s
        self.clock = clock
        self.last_audit_id = 0
        self._waiting: dict[int, float] = {}  # proposal id -> monotonic deadline for its email
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @classmethod
    def from_settings(cls, settings: Any = None, session_factory: Callable[[], Session] | None = None) -> Followup:
        if settings is None:
            from .config import get_settings

            settings = get_settings()
        explainer = notifier = None
        if settings.explain_enabled:
            from .explain import ExplainWorker, OllamaClient

            explainer = ExplainWorker(OllamaClient.from_settings(settings), session_factory=session_factory)
        if settings.notify_enabled:
            from .notify import Notifier

            notifier = Notifier.from_settings(settings, session_factory=session_factory)
        return cls(
            explainer=explainer, notifier=notifier, session_factory=session_factory,
            email_wait_s=settings.notify_explain_wait_s,
        )

    # ------------------------------------------------------------------ lifecycle

    def prime(self) -> None:
        """Start after the newest audit event (no email flood on restart), and queue
        explanations for recent proposals that still have none."""
        with session_for(self.sf) as s:
            self.last_audit_id = s.scalar(select(func.max(AuditEvent.id))) or 0
            missing = []
            if self.explainer is not None:
                since = self.clock() - timedelta(hours=BACKFILL_HOURS)
                missing = s.execute(
                    select(Proposal.id, Proposal.status)
                    .where(Proposal.rationale.is_(None), Proposal.created_at >= since)
                    .order_by(Proposal.id.desc())
                    .limit(BACKFILL_MAX)
                ).all()
        for pid, status in missing:
            self.explainer.submit(pid, urgent=status == "PROPOSED")
        if missing:
            log.info("event=explain_backfill n=%s", len(missing))

    def start(self) -> Followup:
        if self.explainer is not None:
            self.explainer.start()
        self.prime()
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="followup", daemon=True)
        self._thread.start()
        log.info(
            "event=followup_started explain=%s notify=%s",
            self.explainer is not None,
            None if self.notifier is None else self.notifier.mailer.transport,
        )
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(5)
            self._thread = None
        if self.explainer is not None:
            self.explainer.stop()

    def _run(self) -> None:
        while not self._stop.wait(self.interval):
            try:
                self.tick()
            except Exception:  # keep following; the next tick retries
                log.exception("followup tick failed")

    # ------------------------------------------------------------------ work

    def _email_new(self, proposal_id: int, *_: Any) -> None:
        with self._lock:
            if self._waiting.pop(proposal_id, None) is None:
                return  # already sent by the deadline path
        if self.notifier is not None:
            self.notifier.on_created(proposal_id)

    def tick(self) -> int:
        """One poll of the audit log. Returns how many audit events were handled."""
        with session_for(self.sf) as s:
            rows = s.scalars(
                select(AuditEvent).where(AuditEvent.id > self.last_audit_id).order_by(AuditEvent.id)
            ).all()
            events = [(e.proposal_id, e.to_dict()) for e in rows]
            if not rows and self.last_audit_id and (s.scalar(select(func.max(AuditEvent.id))) or 0) < self.last_audit_id:
                log.info("event=followup_reset why='audit log shrank (database recreated, e.g. a replay)'")
                self.last_audit_id = 0
        for pid, ev in events:
            self.last_audit_id = max(self.last_audit_id, ev["id"])
            if ev["from_status"] is None:
                self._created(pid, ev["to_status"])
            elif self.notifier is not None:
                self.notifier.on_transition(pid, ev)
        self._email_overdue()
        if self.notifier is not None:
            self.notifier.tick()
        return len(events)

    def _created(self, pid: int, status: str) -> None:
        if status == "PROPOSED" and self.notifier is not None:
            with self._lock:
                self._waiting[pid] = time.monotonic() + self.email_wait_s
        if self.explainer is not None:
            cb = self._email_new if status == "PROPOSED" else (self.notifier.on_created if self.notifier else None)
            self.explainer.submit(pid, cb, urgent=status == "PROPOSED")
        elif self.notifier is not None:
            self._email_new(pid)

    def _email_overdue(self) -> None:
        """Explanation is slow (CPU-only Ollama): send with what we have (the template)."""
        now = time.monotonic()
        with self._lock:
            due = [pid for pid, t in self._waiting.items() if t <= now]
            for pid in due:
                del self._waiting[pid]
        for pid in due:
            log.info("event=email_without_llm proposal_id=%s wait_s=%s", pid, self.email_wait_s)
            if self.notifier is not None:
                self.notifier.on_created(pid)
