"""End-of-day numbers from the proposal store (audit events are the source of truth for
what happened during the day)."""

from __future__ import annotations

from collections import Counter
from datetime import date, datetime, time, timedelta
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..explain.facts import NY
from ..proposals.models import AuditEvent, Proposal


def day_bounds(day: date) -> tuple[datetime, datetime]:
    start = datetime.combine(day, time(0), tzinfo=NY)
    return start, start + timedelta(days=1)


def eod_summary(day: date, session: Session) -> dict[str, Any]:
    start, end = day_bounds(day)
    events = session.scalars(
        select(AuditEvent).where(AuditEvent.at >= start, AuditEvent.at < end).order_by(AuditEvent.id)
    ).all()
    n = Counter(e.to_status for e in events if e.from_status is not None)
    created = Counter(e.to_status for e in events if e.from_status is None)
    pids = sorted({e.proposal_id for e in events})
    props = {p.id: p for p in session.scalars(select(Proposal).where(Proposal.id.in_(pids))).all()} if pids else {}

    shadow_reasons: Counter[str] = Counter()
    trades = []
    pnl = 0.0
    for pid in pids:
        p = props[pid]
        if p.status == "SHADOW":
            reason = (p.trail or {}).get("shadow_reason") or "unknown"
            shadow_reasons[reason.split(":", 1)[0]] += 1
            continue
        o = p.order
        t_pnl = None
        if o is not None and o.realized_pnl is not None and o.exit_at is not None and start <= o.exit_at < end:
            t_pnl = float(o.realized_pnl)
            pnl += t_pnl
        trades.append({
            "id": p.id, "symbol": p.symbol, "side": p.side, "strategy": p.strategy, "status": p.status,
            "pnl": t_pnl, "exit_reason": o.exit_reason if o is not None else None,
        })
    return {
        "date": day.isoformat(),
        "proposed": created.get("PROPOSED", 0),
        "shadow": created.get("SHADOW", 0),
        "approved": n.get("APPROVED", 0),
        "rejected": n.get("REJECTED", 0),
        "expired": n.get("EXPIRED", 0),
        "submitted": n.get("SUBMITTED", 0),
        "filled": n.get("FILLED", 0),
        "closed": n.get("CLOSED", 0),
        "cancelled": n.get("CANCELLED", 0),
        "realized_pnl": round(pnl, 2),
        "trades": trades,
        "shadow_reasons": dict(shadow_reasons.most_common()),
        "activity": len(events),
    }
