"""Background explainer: a queue and one daemon thread, so Ollama latency never touches
the engine or a request handler. One explanation at a time (a local 7B model is not
faster in parallel). PROPOSED rows jump the queue ahead of SHADOW research rows."""

from __future__ import annotations

import itertools
import logging
import queue
import threading
from collections.abc import Callable
from typing import Any

from sqlalchemy.orm import Session

from .ollama import OllamaClient
from .service import Explanation, explain_and_store

log = logging.getLogger("daytrader.explain")

Callback = Callable[[int, Explanation | None], Any]


class ExplainWorker:
    def __init__(
        self,
        client: OllamaClient | None,
        *,
        session_factory: Callable[[], Session] | None = None,
        publish: bool = True,
    ) -> None:
        self.client = client
        self.session_factory = session_factory
        self.publish = publish
        # (priority, seq, proposal_id, callback, force); priority 0 = PROPOSED, 1 = other, -1 = stop
        self._q: queue.PriorityQueue[tuple[int, int, int, Callback | None, bool]] = queue.PriorityQueue()
        self._seq = itertools.count()
        self._pending: set[int] = set()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None

    def submit(
        self, proposal_id: int, callback: Callback | None = None, *, force: bool = False, urgent: bool = False
    ) -> bool:
        """Queue a proposal (urgent = a PROPOSED row the trader may act on). Returns False
        if it is already queued."""
        with self._lock:
            if proposal_id in self._pending:
                return False
            self._pending.add(proposal_id)
        self._q.put((0 if urgent else 1, next(self._seq), proposal_id, callback, force))
        return True

    @property
    def backlog(self) -> int:
        return self._q.qsize()

    def start(self) -> ExplainWorker:
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(target=self._run, name="explainer", daemon=True)
            self._thread.start()
        return self

    def stop(self, timeout: float = 5.0) -> None:
        if self._thread is not None:
            self._q.put((-1, next(self._seq), -2, None, False))  # jumps the queue
            self._thread.join(timeout)
            self._thread = None

    def drain(self, timeout: float | None = None) -> None:
        """Block until everything queued so far is done (CLI and tests)."""
        if self._thread is None:
            self.start()
        done = threading.Event()
        self._q.put((8, next(self._seq), -1, lambda *_: done.set(), False))
        done.wait(timeout)

    def run_one(self, proposal_id: int, callback: Callback | None = None, force: bool = False) -> Explanation | None:
        e = None
        try:
            if proposal_id >= 0:
                e = explain_and_store(
                    proposal_id, self.client, session_factory=self.session_factory, force=force, publish=self.publish
                )
        except Exception:  # a bad row must not kill the worker
            log.exception("event=explain_failed proposal_id=%s", proposal_id)
        finally:
            with self._lock:
                self._pending.discard(proposal_id)
        if callback is not None:
            try:
                callback(proposal_id, e)
            except Exception:
                log.exception("explain callback failed for proposal %s", proposal_id)
        return e

    def _run(self) -> None:
        while True:
            _, _, pid, callback, force = self._q.get()
            if pid == -2:
                return
            self.run_one(pid, callback, force)
