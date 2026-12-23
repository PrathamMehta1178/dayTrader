"""Proposal endpoints: feed, detail, chart bars, approve/reject."""

from __future__ import annotations

import logging
from datetime import date, datetime, time, timezone
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, Request
from sqlalchemy import select
from sqlalchemy.orm import Session

from .. import proposals as P
from ..proposals import IllegalTransition, Proposal, ProposalExpired, ProposalNotFound
from . import events
from .deps import current_actor, get_session, now
from .schemas import BarsOut, Decision, ProposalDetail, ProposalList

log = logging.getLogger(__name__)
NY = ZoneInfo("America/New_York")
DEFAULT_OR_MINUTES = 15

router = APIRouter(prefix="/api/proposals", tags=["proposals"])


def _load(s: Session, proposal_id: int) -> Proposal:
    try:
        return P.get(proposal_id, session=s)
    except ProposalNotFound:
        raise HTTPException(404, f"proposal {proposal_id} not found") from None


def _actions(p: Proposal, at: datetime) -> list[str]:
    """What the dashboard may offer. Generic over statuses the API doesn't know about."""
    try:
        allowed = {x.value for x in P.TRANSITIONS[P.ProposalStatus(p.status)]}
    except (ValueError, KeyError):
        return []
    out = []
    if "APPROVED" in allowed and p.expires_at > at:
        out.append("approve")
    if "REJECTED" in allowed:
        out.append("reject")
    return out


def _detail(p: Proposal, at: datetime) -> dict[str, Any]:
    d = p.to_dict()
    d.update(events.proposal_summary(p))
    d["rationale"] = p.rationale
    d["actions"] = _actions(p, at)
    return d


def _ny_day_bounds_utc(day: date) -> tuple[datetime, datetime]:
    start = datetime.combine(day, time(0), NY)
    end = start + pd.Timedelta(days=1)
    return start.astimezone(timezone.utc), end.astimezone(timezone.utc)


@router.get("", response_model=ProposalList)
def list_proposals(
    status: str | None = Query(None, description="one status or comma-separated, e.g. PROPOSED,APPROVED"),
    day: date | None = Query(None, alias="date", description="session date (America/New_York), YYYY-MM-DD"),
    limit: int = Query(100, ge=1, le=1000),
    s: Session = Depends(get_session),
) -> dict:
    """Newest first. Status is matched as a plain string, so new statuses (e.g. SHADOW)
    work without an API change; an unknown status simply matches nothing."""
    q = select(Proposal)
    if status:
        wanted = [x.strip().upper() for x in status.split(",") if x.strip()]
        q = q.where(Proposal.status.in_(wanted))
    if day is not None:
        lo, hi = _ny_day_bounds_utc(day)
        q = q.where(Proposal.created_at >= lo, Proposal.created_at < hi)
    rows = s.scalars(q.order_by(Proposal.created_at.desc(), Proposal.id.desc()).limit(limit)).all()
    items = [events.proposal_summary(p) for p in rows]
    return {"items": items, "count": len(items)}


@router.get("/{proposal_id}", response_model=ProposalDetail)
def get_proposal(proposal_id: int, request: Request, s: Session = Depends(get_session)) -> dict:
    return _detail(_load(s, proposal_id), now(request))


def _decided(request: Request, s: Session, p: Proposal, bg: BackgroundTasks | None = None) -> dict:
    s.commit()
    s.refresh(p)
    events.publish(events.proposal_event(p, created=False))
    if bg is not None and p.status == P.ProposalStatus.APPROVED.value:
        hook = request.app.state.on_approved
        if hook is not None:
            bg.add_task(hook, p.id)
    return _detail(p, now(request))


def _note_last_event(p: Proposal, note: str | None) -> None:
    if note and p.events and not p.events[-1].note:
        p.events[-1].note = note


@router.post("/{proposal_id}/approve", response_model=ProposalDetail)
def approve_proposal(
    proposal_id: int,
    request: Request,
    bg: BackgroundTasks,
    body: Decision | None = None,
    actor: str = Depends(current_actor),
    s: Session = Depends(get_session),
) -> dict:
    """PROPOSED -> APPROVED, after the price and risk re-check (#27) when the app has a
    revalidator. A stale price (through the stop, at the target, or more than
    approve_max_drift_r from entry) moves the proposal to EXPIRED; any other failed check
    leaves it PROPOSED. Both answer 409 with the reasons, and the check is recorded in
    trail["revalidation"] and the audit log. Order execution (#28) plugs in through
    `create_app(on_approved=...)`, which runs after the response with the proposal id."""
    note = body.note if body else None
    override = body.shares if body else None
    p = _load(s, proposal_id)
    at = now(request)
    shares = None
    reval = request.app.state.revalidator
    if p.status == P.ProposalStatus.PROPOSED.value and p.expires_at > at:
        if reval is not None:
            rv = _revalidate(request, s, p, reval, at, actor, override)
            shares = rv.shares
            ok = f"re-check ok: price {rv.price}, {rv.shares} shares"
            note = f"{note} | {ok}" if note else ok
        elif override is not None:
            if override > p.shares:
                raise HTTPException(409, {
                    "error": "size_override",
                    "message": f"size override {override} exceeds the proposed {p.shares} shares",
                    "status": p.status,
                })  # fmt: skip
            shares = override
    try:
        P.approve(proposal_id, actor, now=at, session=s, shares=shares)
    except ProposalExpired as e:
        s.commit()  # the move to EXPIRED is real; keep it
        s.refresh(p)
        events.publish(events.proposal_event(p, created=False))
        raise HTTPException(409, {"error": "expired", "message": str(e), "status": p.status}) from None
    except IllegalTransition as e:
        s.rollback()
        raise HTTPException(409, {"error": "illegal_transition", "message": str(e), "status": e.from_status}) from None
    except ValueError as e:  # a status this API version's state machine doesn't know
        s.rollback()
        raise HTTPException(409, {"error": "illegal_transition", "message": str(e), "status": p.status}) from None
    _note_last_event(p, note)
    return _decided(request, s, p, bg)


def _revalidate(request: Request, s: Session, p: Proposal, reval, at: datetime, actor: str, override: int | None):
    """Run the approval re-check; record it; raise 409 (expiring the proposal if the price
    made the plan stale) unless it passed."""
    others = s.scalars(
        select(Proposal.symbol).where(Proposal.status.in_([x.value for x in P.ACTIVE]), Proposal.id != p.id).distinct()
    ).all()
    rv = reval(p, at, list(others), override)
    record = rv.to_dict() | {"actor": actor, "size_override": override}
    if rv.ok:
        P.record_check(p.id, "revalidation", record, now=at, session=s)
        return rv
    msg = f"approval refused: {rv.message()}"
    if rv.outcome == "expire":
        P.record_check(p.id, "revalidation", record, now=at, session=s)
        P.expire(p.id, msg, actor=actor, now=at, session=s)
        error = "stale_price"
    else:
        P.record_check(p.id, "revalidation", record, actor=actor, note=msg, now=at, session=s)
        error = "revalidation_failed"
    s.commit()
    s.refresh(p)
    events.publish(events.proposal_event(p, created=False))
    log.info("event=approval_refused proposal_id=%s outcome=%s reasons=%r", p.id, rv.outcome, rv.reasons)
    raise HTTPException(409, {"error": error, "message": msg, "status": p.status, "revalidation": rv.to_dict()})


@router.post("/{proposal_id}/reject", response_model=ProposalDetail)
def reject_proposal(
    proposal_id: int,
    request: Request,
    body: Decision | None = None,
    actor: str = Depends(current_actor),
    s: Session = Depends(get_session),
) -> dict:
    reason = (body.note if body else None) or "no reason given"
    p = _load(s, proposal_id)
    try:
        P.reject(proposal_id, actor, reason, now=now(request), session=s)
    except IllegalTransition as e:
        s.rollback()
        raise HTTPException(409, {"error": "illegal_transition", "message": str(e), "status": e.from_status}) from None
    except ValueError as e:  # a status this API version's state machine doesn't know
        s.rollback()
        raise HTTPException(409, {"error": "illegal_transition", "message": str(e), "status": p.status}) from None
    return _decided(request, s, p)


# ---------------------------------------------------------------- chart bars


def _unix(ts: Any) -> int:
    return int(pd.Timestamp(ts).timestamp())


def _levels(p: Proposal, bars: pd.DataFrame) -> list[dict]:
    out = [
        {"name": "entry", "price": p.entry, "source": "proposal"},
        {"name": "stop", "price": p.stop, "source": "proposal"},
        {"name": "target", "price": p.target, "source": "proposal"},
    ]
    feats = (p.trail or {}).get("features") or {}
    hi, lo = feats.get("or_high"), feats.get("or_low")
    if hi is not None and lo is not None:
        out += [
            {"name": "or_high", "price": float(hi), "source": "features"},
            {"name": "or_low", "price": float(lo), "source": "features"},
        ]
        return out
    minutes = int(feats.get("or_minutes") or DEFAULT_OR_MINUTES)
    if not bars.empty:
        first = bars.index[0].normalize() + pd.Timedelta(hours=9, minutes=30)
        rng = bars[(bars.index >= first) & (bars.index < first + pd.Timedelta(minutes=minutes))]
        if len(rng) >= minutes:  # only once the range has fully elapsed
            out += [
                {"name": "or_high", "price": float(rng["high"].max()), "source": "computed"},
                {"name": "or_low", "price": float(rng["low"].min()), "source": "computed"},
            ]
    return out


@router.get("/{proposal_id}/bars", response_model=BarsOut)
def proposal_bars(
    proposal_id: int,
    request: Request,
    feed: str | None = Query(None, pattern="^(sip|iex)$", description="default: iex for today, sip for past days"),
    s: Session = Depends(get_session),
) -> dict:
    """The symbol's 1-min regular-hours bars for the proposal's session, up to now,
    with session VWAP and the levels to draw (entry/stop/target, opening range)."""
    p = _load(s, proposal_id)
    at = now(request)
    day = p.created_at.astimezone(NY).date()
    today = at.astimezone(NY).date()
    feed = feed or ("iex" if day >= today else "sip")
    try:
        bars = request.app.state.bars_loader(p.symbol, day, day, feed=feed)
    except Exception as e:  # missing keys, network, etc.
        log.warning("bars for %s %s failed: %s", p.symbol, day, e)
        raise HTTPException(503, f"could not load bars for {p.symbol} on {day}: {e}") from None
    if bars is None:
        bars = pd.DataFrame()
    if not bars.empty:
        bars = bars[bars.index <= pd.Timestamp(at)]
    if not bars.empty:
        tp = (bars["high"] + bars["low"] + bars["close"]) / 3
        vol = bars["volume"].cumsum()
        vwap = (tp * bars["volume"]).cumsum() / vol.where(vol > 0)
    rows = []
    for i, (ts, r) in enumerate(bars.iterrows()):
        v = vwap.iloc[i]
        rows.append(
            {
                "time": _unix(ts),
                "open": float(r["open"]),
                "high": float(r["high"]),
                "low": float(r["low"]),
                "close": float(r["close"]),
                "volume": float(r["volume"]),
                "vwap": None if pd.isna(v) else round(float(v), 4),
            }
        )
    return {
        "proposal_id": p.id,
        "symbol": p.symbol,
        "session_date": day.isoformat(),
        "feed": feed,
        "proposal_time": _unix(p.created_at) if p.created_at else None,
        "bars": rows,
        "levels": _levels(p, bars),
    }
