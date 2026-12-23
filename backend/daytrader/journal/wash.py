"""Wash-sale flag for the journal (informational only).

Under US tax rules a loss on a sale is deferred if substantially identical stock is bought
within 30 days before or after the sale. dayTrader trades a paper account, so there is no tax
effect at all; the flag only shows where a loss *would* be a wash sale with real money. Not tax
advice.

Rule used (conservative, simple):
- A losing closed trade is flagged when another dayTrader trade in the same symbol and the
  same direction was entered (filled) within 30 calendar days (America/New_York) before or
  after the losing close. Long: the loss sale and a buy. Short: the loss cover and another
  short sale, the mirror case.
- Only dayTrader's own fills are seen: trades made outside dayTrader are not.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any
from zoneinfo import ZoneInfo

from .stats import Row

NY = ZoneInfo("America/New_York")
WINDOW_DAYS = 30
NOTE = (
    "Informational only: a loss with a same-symbol buy within 30 days before or after the sale "
    "would be a wash sale with real money. Paper trades have no tax effect. Not tax advice."
)


def flag_wash_sales(rows: Iterable[Row], window_days: int = WINDOW_DAYS) -> dict[int, dict[str, Any]]:
    """{proposal_id: flag} for each losing closed trade with a same-symbol, same-direction
    entry by another trade within `window_days` of the losing close."""
    executed = [r for r in rows if r.source != "hypothetical" and r.entry_at is not None and r.kind in ("trade", "open")]
    out: dict[int, dict[str, Any]] = {}
    for loss in executed:
        if loss.kind != "trade" or loss.exit_at is None or loss.pnl is None or loss.pnl >= 0:
            continue
        sale_day = loss.exit_at.astimezone(NY).date()
        matches = []
        for o in executed:
            if o.proposal_id == loss.proposal_id or o.symbol != loss.symbol or o.side != loss.side:
                continue
            assert o.entry_at is not None
            gap = (o.entry_at.astimezone(NY).date() - sale_day).days
            if abs(gap) <= window_days:
                matches.append({"proposal_id": o.proposal_id, "entry_at": o.entry_at.isoformat(), "days": gap})
        if matches:
            out[loss.proposal_id] = {
                "flag": True,
                "loss": round(loss.pnl, 2),
                "matches": sorted(matches, key=lambda m: m["days"]),
                "window_days": window_days,
                "note": NOTE,
            }
    return out
