"""Journal & stats endpoints (#34): performance of executed paper trades, hypothetical
outcomes of proposals that never traded (shadow, rejected, expired, cancelled), notes and
tags per proposal, wash-sale flags, CSV export.

Hypothetical outcomes are read from a cache; missing ones are computed in a background task
after the response (see journal.outcomes), so these endpoints never wait on bar downloads.
"""

from __future__ import annotations

from datetime import date, datetime

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, Request
from fastapi.responses import Response
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from ..journal import outcomes as O
from ..journal import service as J
from ..journal.stats import actual_stats, hypothetical_stats
from ..journal.wash import NOTE as WASH_NOTE
from .deps import current_actor, get_session, now

router = APIRouter(prefix="/api/journal", tags=["journal"])

METHOD_NOTE = (
    "Hypothetical outcomes use the backtest fill model: entry at the next bar's open plus "
    "slippage (cost model: max(2 bps, 10% of 1-min ATR%) per side), the proposal's stop and "
    "target, stop first when a bar touches both, time exit after 120 bars or 5 min before the "
    "close. Computed once each session is over. R = net P&L per share / planned risk per share."
)


class JournalUpdate(BaseModel):
    notes: str | None = Field(default=None, max_length=10_000)
    tags: list[str] | None = Field(default=None, max_length=J.MAX_TAGS)


def _labeling(request: Request, s: Session, bg: BackgroundTasks | None, start: date | None, end: date | None) -> dict:
    """Report the cache state for the range and, if anything is missing, label it after the
    response."""
    labeler: O.OutcomeLabeler = request.app.state.labeler
    lo, hi = J.day_bounds(start, end)
    pending = labeler.pending_count(s, lo, hi)
    scheduled = bool(pending and bg is not None and not labeler.running)
    if scheduled:
        bg.add_task(labeler.run, lo, hi)
    return {"pending": pending, "running": labeler.running or scheduled, "last_error": labeler.last_error}


def _rows(s: Session, **kw) -> list:
    try:
        return J.load_rows(s, **kw)
    except J.JournalError as e:
        raise HTTPException(422, str(e)) from None


@router.get("")
def journal(
    request: Request,
    bg: BackgroundTasks,
    start: date | None = Query(None, description="first session date (ET), YYYY-MM-DD"),
    end: date | None = Query(None, description="last session date (ET), inclusive"),
    scope: str = Query("shown", description="all | shown (not shadow) | trades (filled/closed) | shadow"),
    strategy: str | None = None,
    side: str | None = Query(None, pattern="^(long|short)$"),
    symbol: str | None = None,
    limit: int = Query(500, ge=1, le=5000),
    s: Session = Depends(get_session),
) -> dict:
    """Journal rows, newest first: outcome (actual or hypothetical), notes, tags, wash-sale
    flag and a link to the proposal's decision trail."""
    rows = _rows(s, start=start, end=end, scope=scope, strategy=strategy, side=side, symbol=symbol)
    rows.reverse()
    items = [J.row_dict(r) for r in rows[:limit]]
    return {
        "items": items,
        "count": len(items),
        "total": len(rows),
        "labeling": _labeling(request, s, bg, start, end),
        "wash_sale_note": WASH_NOTE,
    }


@router.get("/stats")
def stats(
    request: Request,
    bg: BackgroundTasks,
    start: date | None = None,
    end: date | None = None,
    s: Session = Depends(get_session),
) -> dict:
    """Executed-trade stats (count, win rate, avg R and $, total P&L, max drawdown, avg hold,
    approval rate, rejected/expired counts) and the same outcome stats for proposals that
    never traded, overall and per day / strategy / side (and per kind for hypothetical)."""
    rows = _rows(s, start=start, end=end, scope="all")
    return {
        "range": {"start": start.isoformat() if start else None, "end": end.isoformat() if end else None},
        "actual": actual_stats(rows),
        "hypothetical": hypothetical_stats(rows),
        "wash_sales": sum(1 for r in rows if r.wash_sale),
        "labeling": _labeling(request, s, bg, start, end),
        "method": METHOD_NOTE,
        "wash_sale_note": WASH_NOTE,
    }


@router.get("/export.csv")
def export_csv(
    start: date | None = None,
    end: date | None = None,
    scope: str = Query("shown"),
    s: Session = Depends(get_session),
) -> Response:
    rows = _rows(s, start=start, end=end, scope=scope)
    name = f"daytrader-journal-{scope}-{start or 'all'}-{end or 'now'}.csv"
    return Response(
        J.to_csv(rows),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{name}"', "Cache-Control": "no-store"},
    )


@router.put("/{proposal_id}")
def update_entry(
    proposal_id: int,
    body: JournalUpdate,
    request: Request,
    actor: str = Depends(current_actor),
    s: Session = Depends(get_session),
) -> dict:
    """Set the notes and/or tags of one proposal (fields left out are kept)."""
    at: datetime = now(request)
    try:
        j = J.save_entry(s, proposal_id, notes=body.notes, tags=body.tags, now=at)
    except LookupError:
        raise HTTPException(404, f"proposal {proposal_id} not found") from None
    except J.JournalError as e:
        raise HTTPException(422, str(e)) from None
    s.commit()
    return {"proposal_id": proposal_id, **j.to_dict(), "actor": actor}
