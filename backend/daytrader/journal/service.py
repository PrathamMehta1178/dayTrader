"""Journal queries: proposals joined with their outcome (actual or hypothetical), the trader's
notes and tags, and the wash-sale flag; plus notes upsert and CSV export."""

from __future__ import annotations

import csv
import io
from collections.abc import Iterable
from datetime import date, datetime, time, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo

from sqlalchemy import select
from sqlalchemy.orm import Session, lazyload

from ..proposals.models import HypotheticalOutcome, JournalEntry, Proposal
from .stats import Row, r_multiple
from .wash import WINDOW_DAYS, flag_wash_sales

NY = ZoneInfo("America/New_York")
SCOPES = ("all", "trades", "shown", "shadow")
KIND = {
    "CLOSED": "trade",
    "FILLED": "open",
    "SHADOW": "shadow",
    "REJECTED": "rejected",
    "EXPIRED": "expired",
    "CANCELLED": "cancelled",
    "PROPOSED": "pending",
    "APPROVED": "working",
    "SUBMITTED": "working",
}
MAX_TAGS = 20
MAX_TAG_LEN = 32


class JournalError(ValueError):
    pass


def day_bounds(start: date | None, end: date | None) -> tuple[datetime | None, datetime | None]:
    """[start, end] session dates (America/New_York, inclusive) as a UTC [lo, hi) range."""
    lo = datetime.combine(start, time(0), NY).astimezone(timezone.utc) if start else None
    hi = datetime.combine(end + timedelta(days=1), time(0), NY).astimezone(timezone.utc) if end else None
    return lo, hi


def _row(p: Proposal, h: HypotheticalOutcome | None, j: JournalEntry | None) -> Row:
    kind = KIND.get(p.status, p.status.lower())
    r = Row(
        proposal_id=p.id,
        day=p.created_at.astimezone(NY).date(),
        created_at=p.created_at,
        symbol=p.symbol,
        strategy=p.strategy,
        side=p.side,
        status=p.status,
        kind=kind,
        shares=p.shares,
        entry=p.entry,
        stop=p.stop,
        target=p.target,
        notes=j.notes if j else None,
        tags=list(j.tags or []) if j else [],
        reject_reason=p.reject_reason,
    )
    o = p.order
    if o is not None and o.filled_at is not None:
        r.entry_at, r.entry_price = o.filled_at, o.filled_avg_price
        r.qty = o.filled_qty or p.shares
    if p.status == "CLOSED" and o is not None and o.realized_pnl is not None:
        r.source = "actual"
        r.exit_at, r.exit_price, r.outcome = o.exit_at, o.exit_price, o.exit_reason
        r.pnl = round(o.realized_pnl, 2)
        qty = r.qty or p.shares
        rr = r_multiple(o.realized_pnl / qty, r.risk_per_share) if qty else None
        r.r = None if rr is None else round(rr, 4)
    elif h is not None:
        r.outcome_status, r.skip_reason = h.status, h.skip_reason
        if h.status == "ok":
            r.source = "hypothetical"
            r.outcome = h.outcome
            r.entry_at, r.entry_price = h.entry_at, h.entry_price
            r.exit_at, r.exit_price = h.exit_at, h.exit_price
            r.qty = p.shares or None
            r.pnl, r.r = h.pnl, h.net_r
    elif kind in ("shadow", "rejected", "expired", "cancelled"):
        r.outcome_status = "pending"
    return r


def _scope_filter(q, scope: str):
    if scope == "trades":
        return q.where(Proposal.status.in_(["CLOSED", "FILLED"]))
    if scope == "shown":
        return q.where(Proposal.status != "SHADOW")
    if scope == "shadow":
        return q.where(Proposal.status == "SHADOW")
    return q


def load_rows(
    s: Session,
    start: date | None = None,
    end: date | None = None,
    *,
    scope: str = "all",
    strategy: str | None = None,
    side: str | None = None,
    symbol: str | None = None,
) -> list[Row]:
    """Journal rows for proposals created in [start, end] (ET session dates), oldest first."""
    if scope not in SCOPES:
        raise JournalError(f"scope must be one of {', '.join(SCOPES)}")
    lo, hi = day_bounds(start, end)
    q = (
        select(Proposal, HypotheticalOutcome, JournalEntry)
        .outerjoin(HypotheticalOutcome, HypotheticalOutcome.proposal_id == Proposal.id)
        .outerjoin(JournalEntry, JournalEntry.proposal_id == Proposal.id)
        .options(lazyload(Proposal.events))
    )
    if lo is not None:
        q = q.where(Proposal.created_at >= lo)
    if hi is not None:
        q = q.where(Proposal.created_at < hi)
    if strategy:
        q = q.where(Proposal.strategy == strategy)
    if side:
        q = q.where(Proposal.side == side)
    if symbol:
        q = q.where(Proposal.symbol == symbol.upper())
    q = _scope_filter(q, scope).order_by(Proposal.created_at, Proposal.id)
    rows = [_row(p, h, j) for p, h, j in s.execute(q).all()]
    _attach_wash_sales(s, rows, lo, hi)
    return rows


def _attach_wash_sales(s: Session, rows: list[Row], lo: datetime | None, hi: datetime | None) -> None:
    """Wash-sale flags need trades up to 30 days either side of the range."""
    losers = [r for r in rows if r.source == "actual" and r.pnl is not None and r.pnl < 0]
    if not losers:
        return
    pad = timedelta(days=WINDOW_DAYS + 2)
    q = select(Proposal).where(Proposal.status.in_(["CLOSED", "FILLED"])).options(lazyload(Proposal.events))
    if lo is not None:
        q = q.where(Proposal.created_at >= lo - pad)
    if hi is not None:
        q = q.where(Proposal.created_at < hi + pad)
    executed = [_row(p, None, None) for p in s.scalars(q).all()]
    flags = flag_wash_sales(executed)
    for r in rows:
        r.wash_sale = flags.get(r.proposal_id)


def row_dict(r: Row) -> dict[str, Any]:
    iso = lambda d: d.isoformat() if d else None  # noqa: E731
    return {
        "proposal_id": r.proposal_id,
        "day": r.day.isoformat(),
        "created_at": iso(r.created_at),
        "symbol": r.symbol,
        "strategy": r.strategy,
        "side": r.side,
        "status": r.status,
        "kind": r.kind,
        "shares": r.shares,
        "entry": r.entry,
        "stop": r.stop,
        "target": r.target,
        "source": r.source,
        "outcome_status": r.outcome_status,
        "skip_reason": r.skip_reason,
        "outcome": r.outcome,
        "entry_at": iso(r.entry_at),
        "entry_price": r.entry_price,
        "exit_at": iso(r.exit_at),
        "exit_price": r.exit_price,
        "qty": r.qty,
        "pnl": r.pnl,
        "r": r.r,
        "hold_min": None if r.hold_minutes is None else round(r.hold_minutes, 1),
        "reject_reason": r.reject_reason,
        "notes": r.notes,
        "tags": r.tags,
        "wash_sale": r.wash_sale,
        "link": f"/proposals/{r.proposal_id}",
    }


def normalize_tags(tags: Iterable[str]) -> list[str]:
    out: list[str] = []
    for t in tags:
        t = " ".join(str(t).split()).strip().lower()
        if not t:
            continue
        if len(t) > MAX_TAG_LEN:
            raise JournalError(f"tag too long (max {MAX_TAG_LEN} characters): {t[:40]}")
        if t not in out:
            out.append(t)
    if len(out) > MAX_TAGS:
        raise JournalError(f"at most {MAX_TAGS} tags")
    return out


def save_entry(
    s: Session, proposal_id: int, *, notes: str | None, tags: Iterable[str] | None, now: datetime
) -> JournalEntry:
    """Create or replace the notes/tags of one proposal. Fields given as None are kept."""
    if s.get(Proposal, proposal_id) is None:
        raise LookupError(f"proposal {proposal_id} not found")
    j = s.get(JournalEntry, proposal_id)
    if j is None:
        j = JournalEntry(proposal_id=proposal_id, notes=None, tags=[], updated_at=now)
        s.add(j)
    if notes is not None:
        j.notes = notes.strip() or None
    if tags is not None:
        j.tags = normalize_tags(tags)
    j.updated_at = now
    s.flush()
    return j


CSV_COLUMNS = [
    "proposal_id", "day", "created_at", "symbol", "strategy", "side", "status", "kind", "shares",
    "entry", "stop", "target", "source", "outcome", "entry_at", "entry_price", "exit_at", "exit_price",
    "qty", "pnl", "r", "hold_min", "skip_reason", "reject_reason", "wash_sale", "tags", "notes", "link",
]  # fmt: skip
_FORMULA_START = ("=", "+", "-", "@", "\t", "\r")


def _cell(v: Any) -> Any:
    """Text cells that a spreadsheet would run as a formula get a leading apostrophe."""
    if isinstance(v, str) and v.startswith(_FORMULA_START):
        return "'" + v
    return v


def to_csv(rows: Iterable[Row]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(CSV_COLUMNS)
    for r in rows:
        d = row_dict(r)
        d["tags"] = ";".join(r.tags)
        d["wash_sale"] = "yes" if r.wash_sale else ""
        w.writerow([_cell(d[c]) for c in CSV_COLUMNS])  # numbers pass through unchanged
    return buf.getvalue()
