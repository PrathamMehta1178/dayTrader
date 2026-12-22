"""In-process event bus for dashboard push updates.

The engine (or any code in the API process) calls `publish(event)` with a JSON-safe dict;
every connected websocket client receives it. `publish` is thread-safe and never blocks:
it can be called from the engine's thread, a sync request handler or the event loop.

Events can carry a `dedup_key`. The bus delivers each key once, so the same change
published in-process *and* found by the API's DB poller (used when the engine runs in
another process) reaches clients only once. `proposal_event()` builds the standard
proposal events with such a key.

Event shapes sent to clients:

    {"type": "proposal.created" | "proposal.updated", "at": iso, "proposal": {summary}}
    {"type": "hello", "at": iso}                  (sent once on connect)
"""

from __future__ import annotations

import asyncio
import threading
from collections import OrderedDict
from datetime import datetime, timezone
from typing import Any

PROPOSAL_CREATED = "proposal.created"
PROPOSAL_UPDATED = "proposal.updated"

_DEDUP_MAX = 10_000
_QUEUE_MAX = 1_000


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class EventBus:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._subs: list[tuple[asyncio.AbstractEventLoop, asyncio.Queue]] = []
        self._seen: OrderedDict[str, None] = OrderedDict()

    def subscribe(self) -> asyncio.Queue:
        """Register a queue on the running loop. Call from async code; pair with unsubscribe."""
        q: asyncio.Queue = asyncio.Queue(maxsize=_QUEUE_MAX)
        with self._lock:
            self._subs.append((asyncio.get_running_loop(), q))
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        with self._lock:
            self._subs = [(lp, x) for lp, x in self._subs if x is not q]

    @property
    def subscriber_count(self) -> int:
        with self._lock:
            return len(self._subs)

    def publish(self, event: dict[str, Any]) -> bool:
        """Deliver `event` to every subscriber. Returns False if it was a duplicate."""
        event = dict(event)
        key = event.pop("dedup_key", None)
        event.setdefault("at", _now_iso())
        with self._lock:
            if key is not None:
                if key in self._seen:
                    return False
                self._seen[key] = None
                if len(self._seen) > _DEDUP_MAX:
                    self._seen.popitem(last=False)
            subs = list(self._subs)
        for loop, q in subs:
            try:
                loop.call_soon_threadsafe(_put, q, event)
            except RuntimeError:  # loop closed: subscriber is gone
                self.unsubscribe(q)
        return True

    def reset(self) -> None:
        with self._lock:
            self._subs.clear()
            self._seen.clear()


def _put(q: asyncio.Queue, event: dict) -> None:
    if q.full():  # slow client: drop its oldest event rather than block everyone
        try:
            q.get_nowait()
        except asyncio.QueueEmpty:
            pass
    q.put_nowait(event)


bus = EventBus()


def publish(event: dict[str, Any]) -> bool:
    """Publish an event to all dashboard websocket clients (thread-safe)."""
    return bus.publish(event)


def proposal_summary(p: Any) -> dict[str, Any]:
    """Feed-row shape: Proposal.to_dict() without trail/orders/audit, plus derived fields.
    Unknown/new columns pass through untouched."""
    d = p.to_dict()
    for k in ("trail", "orders", "audit"):
        d.pop(k, None)
    risk = abs(d["entry"] - d["stop"]) if d.get("entry") is not None and d.get("stop") is not None else None
    reward = abs(d["target"] - d["entry"]) if d.get("target") is not None and d.get("entry") is not None else None
    d["risk_per_share"] = round(risk, 4) if risk is not None else None
    d["reward_risk"] = round(reward / risk, 2) if risk and reward is not None else None
    d["has_rationale"] = bool(d.get("rationale"))
    d.pop("rationale", None)
    events = getattr(p, "events", None) or []
    d["last_audit_id"] = events[-1].id if events else None
    return d


def proposal_event(p: Any, created: bool | None = None, reason: str = "state") -> dict[str, Any]:
    """Standard proposal event. `created` defaults to "only the creation audit event exists".
    `reason` distinguishes non-state updates (e.g. "rationale") for de-duplication."""
    summary = proposal_summary(p)
    if created is None:
        events = getattr(p, "events", None) or []
        created = len(events) <= 1
    return {
        "type": PROPOSAL_CREATED if created else PROPOSAL_UPDATED,
        "proposal": summary,
        "dedup_key": f"proposal:{summary['id']}:{summary['last_audit_id']}:{reason}",
    }


def publish_proposal(p: Any, created: bool | None = None, reason: str = "state") -> bool:
    """Convenience for the engine: `publish_proposal(proposal)` after create/transition,
    `publish_proposal(p, reason="rationale")` after set_rationale."""
    return publish(proposal_event(p, created, reason))
