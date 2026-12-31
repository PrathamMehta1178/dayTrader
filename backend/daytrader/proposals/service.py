"""Proposal service: creation, the state machine, and queries.

    PROPOSED  -> APPROVED | REJECTED | EXPIRED
    APPROVED  -> SUBMITTED | CANCELLED
    SUBMITTED -> FILLED | CANCELLED
    FILLED    -> CLOSED
    SHADOW    (terminal from creation: recorded by the engine, never shown or approvable)

Every transition is a conditional UPDATE (`WHERE status = <expected>`) plus an AuditEvent
in the same transaction, so two concurrent approvals can never both succeed: the loser
gets IllegalTransition. Creation writes an AuditEvent with from_status=None.

Every function accepts `session=`; without it, it opens its own session and commits.
With it, the caller owns the transaction. `now=` is injectable for tests and replay.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping
from datetime import date, datetime, timedelta, timezone
from typing import Any

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from ..risk import RiskDecision
from ..strategies.base import Setup
from .db import session_scope
from .models import AuditEvent, Order, Proposal, ProposalStatus

S = ProposalStatus

TRANSITIONS: dict[ProposalStatus, frozenset[ProposalStatus]] = {
    S.PROPOSED: frozenset({S.APPROVED, S.REJECTED, S.EXPIRED}),
    S.APPROVED: frozenset({S.SUBMITTED, S.CANCELLED}),
    S.SUBMITTED: frozenset({S.FILLED, S.CANCELLED}),
    S.FILLED: frozenset({S.CLOSED}),
    S.REJECTED: frozenset(),
    S.EXPIRED: frozenset(),
    S.CLOSED: frozenset(),
    S.CANCELLED: frozenset(),
    S.SHADOW: frozenset(),
}
TERMINAL = frozenset(s for s, nxt in TRANSITIONS.items() if not nxt)
# statuses that mean "we already have an idea/exposure in this symbol"
ACTIVE = frozenset({S.PROPOSED, S.APPROVED, S.SUBMITTED, S.FILLED})


class ProposalError(Exception):
    pass


class ProposalNotFound(ProposalError, LookupError):
    pass


class IllegalTransition(ProposalError):
    def __init__(self, proposal_id: int, from_status: str, to_status: str, why: str = ""):
        self.proposal_id = proposal_id
        self.from_status = from_status
        self.to_status = to_status
        msg = f"proposal {proposal_id}: cannot go {from_status} -> {to_status}"
        super().__init__(f"{msg} ({why})" if why else msg)


class ProposalExpired(IllegalTransition):
    """Approval arrived after expires_at; the proposal has been moved to EXPIRED."""


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def can_transition(from_status: str, to_status: str) -> bool:
    return S(to_status) in TRANSITIONS[S(from_status)]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _jsonable(obj: Any) -> Any:
    """Make trail data JSON-safe: numpy scalars, NaN, timestamps, dataclasses."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        obj = dataclasses.asdict(obj)
    if isinstance(obj, Mapping):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (datetime, date)):
        return obj.isoformat()
    if hasattr(obj, "item") and callable(obj.item):  # numpy scalar
        try:
            obj = obj.item()
        except (TypeError, ValueError):
            return str(obj)
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    return str(obj)


def _ml_dict(ml: Any) -> dict | None:
    if ml is None:
        return None
    if hasattr(ml, "to_dict"):
        ml = ml.to_dict()
    return _jsonable(ml)


def _load(s: Session, proposal_id: int) -> Proposal:
    p = s.get(Proposal, proposal_id)
    if p is None:
        raise ProposalNotFound(f"proposal {proposal_id} not found")
    return p


def _transition(
    s: Session,
    p: Proposal,
    to: ProposalStatus,
    actor: str,
    now: datetime,
    note: str | None = None,
    **values: Any,
) -> None:
    frm = S(p.status)
    if to not in TRANSITIONS[frm]:
        raise IllegalTransition(p.id, frm, to)
    res = s.execute(
        update(Proposal)
        .where(Proposal.id == p.id, Proposal.status == frm.value)
        .values(status=to.value, **values)
        .execution_options(synchronize_session=False)
    )
    if res.rowcount != 1:
        s.refresh(p)
        raise IllegalTransition(p.id, p.status, to, "status changed concurrently")
    s.refresh(p, ["status", *values])
    s.add(AuditEvent(proposal=p, at=now, from_status=frm.value, to_status=to.value, actor=actor, note=note))
    s.flush()


# ---------------------------------------------------------------------------
# creation
# ---------------------------------------------------------------------------


def create_from_setup(
    setup: Setup,
    risk_decision: RiskDecision,
    ml: Any = None,
    ttl_minutes: float = 5,
    *,
    now: datetime | None = None,
    actor: str = "engine",
    session: Session | None = None,
    extra_trail: Mapping[str, Any] | None = None,
) -> Proposal:
    """Persist a setup that passed risk as a PROPOSED proposal with its full trail.

    `ml` is a dict (or object with to_dict()) from the scorer; `score` and
    `model_version` keys are lifted into columns, the whole thing goes in the trail.
    `extra_trail` (e.g. the engine's gate outcomes) is merged into the trail."""
    if not risk_decision.approved or risk_decision.shares < 1:
        raise ValueError(f"risk decision did not approve {setup.symbol}: {risk_decision.block_reasons}")
    return _insert(
        setup, S.PROPOSED, int(risk_decision.shares), risk_decision, ml, ttl_minutes,
        now=now, actor=actor, session=session, extra_trail=extra_trail, note=None,
    )


def create_shadow(
    setup: Setup,
    reason: str,
    risk_decision: RiskDecision | None = None,
    ml: Any = None,
    *,
    now: datetime | None = None,
    actor: str = "engine",
    session: Session | None = None,
    extra_trail: Mapping[str, Any] | None = None,
) -> Proposal:
    """Record a signal in SHADOW status: logged for research with its full trail, never
    shown to the trader as a trade, never approvable (SHADOW has no outgoing transitions).

    `reason` names the first gate that failed (stored as trail["shadow_reason"] and as
    the creation audit note). `shares` is what risk sizing would have given (0 if unknown);
    expires_at equals created_at since there is nothing to decide."""
    shares = 0
    if risk_decision is not None:
        shares = int(risk_decision.sizing.get("shares", risk_decision.shares) or 0)
    extra = dict(extra_trail or {})
    extra["shadow_reason"] = reason
    return _insert(
        setup, S.SHADOW, shares, risk_decision, ml, 0,
        now=now, actor=actor, session=session, extra_trail=extra, note=reason,
    )


def _insert(
    setup: Setup,
    status: ProposalStatus,
    shares: int,
    risk_decision: RiskDecision | None,
    ml: Any,
    ttl_minutes: float,
    *,
    now: datetime | None,
    actor: str,
    session: Session | None,
    extra_trail: Mapping[str, Any] | None,
    note: str | None,
) -> Proposal:
    now = now or utcnow()
    ml_d = _ml_dict(ml)
    sd = _jsonable(setup.to_dict())
    trail = {
        "setup": {k: v for k, v in sd.items() if k not in ("checks", "features")},
        "checks": sd.get("checks", []),
        "features": sd.get("features", {}),
        "risk": _jsonable(risk_decision.to_dict()) if risk_decision is not None else None,
        "ml": ml_d,
    }
    if extra_trail:
        trail.update(_jsonable(dict(extra_trail)))
    with session_scope(session) as s:
        p = Proposal(
            symbol=setup.symbol.upper(),
            strategy=setup.strategy,
            side=setup.side,
            created_at=now,
            entry=float(setup.entry),
            stop=float(setup.stop),
            target=float(setup.target),
            shares=shares,
            status=status.value,
            ml_score=(float(ml_d["score"]) if ml_d and ml_d.get("score") is not None else None),
            model_version=(str(ml_d["model_version"]) if ml_d and ml_d.get("model_version") else None),
            trail=trail,
            expires_at=now + timedelta(minutes=ttl_minutes),
        )
        s.add(p)
        s.flush()
        s.add(AuditEvent(proposal=p, at=now, from_status=None, to_status=status.value, actor=actor, note=note))
        s.flush()
    return p


def record_check(
    proposal_id: int,
    key: str,
    value: Any,
    *,
    actor: str = "system",
    note: str | None = None,
    now: datetime | None = None,
    session: Session | None = None,
) -> Proposal:
    """Append `value` to trail[key] (a list) and, with `note`, write an AuditEvent that
    keeps the current status (from_status == to_status). Used for checks that do not
    change state, e.g. an approval refused by the price re-check."""
    now = now or utcnow()
    with session_scope(session) as s:
        p = _load(s, proposal_id)
        trail = dict(p.trail or {})
        trail[key] = [*(trail.get(key) or []), _jsonable(value)]
        p.trail = trail
        if note:
            s.add(AuditEvent(proposal=p, at=now, from_status=p.status, to_status=p.status, actor=actor, note=note))
        s.flush()
    return p


def set_rationale(proposal_id: int, rationale: str, *, session: Session | None = None) -> Proposal:
    """Attach the LLM explanation. Not a state change, so no audit event."""
    with session_scope(session) as s:
        p = _load(s, proposal_id)
        p.rationale = rationale
        s.flush()
    return p


# ---------------------------------------------------------------------------
# transitions
# ---------------------------------------------------------------------------


def approve(
    proposal_id: int,
    actor: str,
    *,
    now: datetime | None = None,
    session: Session | None = None,
    shares: int | None = None,
    note: str | None = None,
) -> Proposal:
    """PROPOSED -> APPROVED. If the proposal is past expires_at it is moved to EXPIRED
    instead and ProposalExpired is raised. Approving twice raises IllegalTransition.
    `shares` replaces the proposed size (re-check at approval or trader override)."""
    now = now or utcnow()
    expired = False
    with session_scope(session) as s:
        p = _load(s, proposal_id)
        if p.status == S.PROPOSED and p.expires_at <= now:
            _transition(s, p, S.EXPIRED, "system", now, f"approval by {actor} arrived after expiry", decided_at=now)
            expired = True
        else:
            extra = {"shares": int(shares)} if shares is not None else {}
            if shares is not None and int(shares) != p.shares:
                size = f"size {p.shares} -> {int(shares)} shares"
                note = f"{note} | {size}" if note else size
            _transition(s, p, S.APPROVED, actor, now, note, decided_at=now, **extra)
    if expired:
        raise ProposalExpired(proposal_id, S.PROPOSED, S.APPROVED, f"expired at {p.expires_at.isoformat()}")
    return p


def reject(
    proposal_id: int, actor: str, reason: str, *, now: datetime | None = None, session: Session | None = None
) -> Proposal:
    now = now or utcnow()
    with session_scope(session) as s:
        p = _load(s, proposal_id)
        _transition(s, p, S.REJECTED, actor, now, reason, decided_at=now, reject_reason=reason)
    return p


def expire_stale(now: datetime | None = None, *, session: Session | None = None) -> list[int]:
    """Move every PROPOSED proposal whose expires_at <= now to EXPIRED. Returns their ids."""
    now = now or utcnow()
    done: list[int] = []
    with session_scope(session) as s:
        stale = s.scalars(
            select(Proposal).where(Proposal.status == S.PROPOSED.value, Proposal.expires_at <= now)
        ).all()
        for p in stale:
            try:
                _transition(s, p, S.EXPIRED, "system", now, "ttl elapsed", decided_at=now)
                done.append(p.id)
            except IllegalTransition:
                pass  # approved/rejected concurrently
    return done


def expire(
    proposal_id: int, reason: str, *, actor: str = "engine", now: datetime | None = None, session: Session | None = None
) -> Proposal:
    """PROPOSED -> EXPIRED before its TTL, e.g. because price moved away from the plan."""
    now = now or utcnow()
    with session_scope(session) as s:
        p = _load(s, proposal_id)
        _transition(s, p, S.EXPIRED, actor, now, reason, decided_at=now)
    return p


def mark_submitted(
    proposal_id: int,
    broker_order_id: str,
    *,
    actor: str = "system",
    now: datetime | None = None,
    session: Session | None = None,
) -> Proposal:
    now = now or utcnow()
    with session_scope(session) as s:
        p = _load(s, proposal_id)
        _transition(s, p, S.SUBMITTED, actor, now, f"broker order {broker_order_id}")
        s.add(Order(proposal=p, broker_order_id=broker_order_id, status=S.SUBMITTED.value, submitted_at=now))
        s.flush()
    return p


def mark_filled(
    proposal_id: int,
    filled_avg_price: float,
    filled_qty: int | None = None,
    *,
    filled_at: datetime | None = None,
    actor: str = "broker",
    session: Session | None = None,
) -> Proposal:
    filled_at = filled_at or utcnow()
    with session_scope(session) as s:
        p = _load(s, proposal_id)
        _transition(s, p, S.FILLED, actor, filled_at, f"filled {filled_qty or p.shares} @ {filled_avg_price}")
        o = p.order
        if o is None:  # should not happen, but keep the record consistent
            o = Order(proposal=p, status=S.FILLED.value)
            s.add(o)
        o.status = S.FILLED.value
        o.filled_at = filled_at
        o.filled_avg_price = float(filled_avg_price)
        o.filled_qty = int(filled_qty) if filled_qty is not None else p.shares
        s.flush()
    return p


def close(
    proposal_id: int,
    exit_price: float,
    exit_reason: str,
    *,
    realized_pnl: float | None = None,
    closed_at: datetime | None = None,
    actor: str = "broker",
    session: Session | None = None,
) -> Proposal:
    """FILLED -> CLOSED. exit_reason e.g. target / stop / eod / manual. If realized_pnl
    is not given it is computed from the fill and exit prices."""
    closed_at = closed_at or utcnow()
    with session_scope(session) as s:
        p = _load(s, proposal_id)
        o = p.order
        if realized_pnl is None and o is not None and o.filled_avg_price is not None:
            sign = 1 if p.side == "long" else -1
            qty = o.filled_qty or p.shares
            realized_pnl = round((float(exit_price) - o.filled_avg_price) * qty * sign, 2)
        _transition(s, p, S.CLOSED, actor, closed_at, f"{exit_reason} @ {exit_price}, pnl {realized_pnl}")
        if o is not None:
            o.status = S.CLOSED.value
            o.exit_price = float(exit_price)
            o.exit_at = closed_at
            o.exit_reason = exit_reason
            o.realized_pnl = realized_pnl
        s.flush()
    return p


def cancel(
    proposal_id: int,
    actor: str,
    reason: str | None = None,
    *,
    now: datetime | None = None,
    session: Session | None = None,
) -> Proposal:
    """APPROVED or SUBMITTED -> CANCELLED (e.g. price moved on re-validation, broker
    rejected, order cancelled before fill)."""
    now = now or utcnow()
    with session_scope(session) as s:
        p = _load(s, proposal_id)
        _transition(s, p, S.CANCELLED, actor, now, reason)
        if p.order is not None:
            p.order.status = S.CANCELLED.value
        s.flush()
    return p


# ---------------------------------------------------------------------------
# queries
# ---------------------------------------------------------------------------


def get(proposal_id: int, *, session: Session | None = None) -> Proposal:
    with session_scope(session) as s:
        return _load(s, proposal_id)


def list_pending(now: datetime | None = None, *, session: Session | None = None) -> list[Proposal]:
    """PROPOSED proposals awaiting a decision, oldest first. With `now`, ones already
    past expires_at are left out (call expire_stale to move them)."""
    with session_scope(session) as s:
        q = select(Proposal).where(Proposal.status == S.PROPOSED.value)
        if now is not None:
            q = q.where(Proposal.expires_at > now)
        return list(s.scalars(q.order_by(Proposal.created_at, Proposal.id)).all())


def list_recent(
    limit: int = 50,
    status: str | None = None,
    *,
    include_shadow: bool = False,
    session: Session | None = None,
) -> list[Proposal]:
    """Most recent first. SHADOW rows (research-only signals) are left out unless
    `include_shadow` or status="SHADOW" is given."""
    with session_scope(session) as s:
        q = select(Proposal)
        if status is not None:
            q = q.where(Proposal.status == S(status).value)
        elif not include_shadow:
            q = q.where(Proposal.status != S.SHADOW.value)
        return list(s.scalars(q.order_by(Proposal.created_at.desc(), Proposal.id.desc()).limit(limit)).all())


def active_symbols(*, session: Session | None = None) -> list[str]:
    """Symbols with a proposal that is pending, approved, submitted or filled. Feed this
    to AccountState.pending_proposal_symbols."""
    with session_scope(session) as s:
        q = select(Proposal.symbol).where(Proposal.status.in_([x.value for x in ACTIVE])).distinct()
        return sorted(s.scalars(q).all())


def list_between(
    start: datetime,
    end: datetime,
    *,
    symbol: str | None = None,
    strategy: str | None = None,
    side: str | None = None,
    include_shadow: bool = True,
    session: Session | None = None,
) -> list[Proposal]:
    """Rows created in [start, end), oldest first, optionally filtered. The engine uses it
    for one-signal-per-strategy/symbol/side/day dedupe and the daily budget."""
    with session_scope(session) as s:
        q = select(Proposal).where(Proposal.created_at >= start, Proposal.created_at < end)
        if symbol is not None:
            q = q.where(Proposal.symbol == symbol.upper())
        if strategy is not None:
            q = q.where(Proposal.strategy == strategy)
        if side is not None:
            q = q.where(Proposal.side == side)
        if not include_shadow:
            q = q.where(Proposal.status != S.SHADOW.value)
        return list(s.scalars(q.order_by(Proposal.created_at, Proposal.id)).all())


def list_pending_for(symbol: str, *, session: Session | None = None) -> list[Proposal]:
    """PROPOSED rows for one symbol (for the price-moved-away check)."""
    with session_scope(session) as s:
        q = select(Proposal).where(Proposal.status == S.PROPOSED.value, Proposal.symbol == symbol.upper())
        return list(s.scalars(q.order_by(Proposal.id)).all())
