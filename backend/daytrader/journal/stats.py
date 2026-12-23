"""Performance stats over journal rows. Pure functions: no database, no network.

A row is one proposal with its outcome, either *actual* (a paper trade that closed, P&L from
the broker fill) or *hypothetical* (a proposal that never traded, labeled by the backtest fill
simulation). Only rows with an R multiple count toward the outcome stats.

Conventions:
- R = net P&L per share / planned risk per share (|entry - stop| of the proposal).
- A win is R > 0; breakeven trades count in the total but are not wins.
- Max drawdown is the largest peak-to-trough fall of cumulative P&L (in $ and in R), trades
  ordered by exit time, starting from 0. Reported as a positive number.
- Approval rate = approved / (approved + rejected + expired), over proposals shown to the
  trader (SHADOW excluded). "Approved" means the trader approved it, whatever happened next
  (submitted, filled, closed, or cancelled before a fill).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

APPROVED_STATUSES = frozenset({"APPROVED", "SUBMITTED", "FILLED", "CLOSED", "CANCELLED"})


@dataclass
class Row:
    proposal_id: int
    day: date
    created_at: datetime
    symbol: str
    strategy: str
    side: str
    status: str
    # trade: closed paper trade | open: filled, not closed | pending/approved/submitted: no
    # outcome yet | shadow/rejected/expired/cancelled: never traded (hypothetical outcome)
    kind: str
    shares: int
    entry: float
    stop: float
    target: float
    source: str | None = None  # "actual" | "hypothetical" | None (no outcome yet)
    outcome_status: str | None = None  # ok | skipped | pending (hypothetical only)
    skip_reason: str | None = None
    outcome: str | None = None  # target | stop | time | manual | eod ... (exit reason)
    entry_at: datetime | None = None
    entry_price: float | None = None
    exit_at: datetime | None = None
    exit_price: float | None = None
    qty: int | None = None
    pnl: float | None = None
    r: float | None = None
    notes: str | None = None
    tags: list[str] = field(default_factory=list)
    wash_sale: dict[str, Any] | None = None
    reject_reason: str | None = None

    @property
    def risk_per_share(self) -> float:
        return abs(self.entry - self.stop)

    @property
    def hold_minutes(self) -> float | None:
        if self.entry_at is None or self.exit_at is None:
            return None
        return (self.exit_at - self.entry_at).total_seconds() / 60


def r_multiple(pnl_per_share: float, risk_per_share: float) -> float | None:
    if risk_per_share <= 0:
        return None
    return pnl_per_share / risk_per_share


def max_drawdown(values: Iterable[float]) -> float:
    """Largest peak-to-trough fall of the running sum of `values`, starting at 0."""
    peak = cum = dd = 0.0
    for v in values:
        cum += v
        peak = max(peak, cum)
        dd = max(dd, peak - cum)
    return dd


def _mean(xs: list[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def _round(x: float | None, nd: int) -> float | None:
    return None if x is None else round(x, nd)


def outcome_stats(rows: Iterable[Row]) -> dict[str, Any]:
    """Count, win rate, average/total R and $, max drawdown and average hold of the rows that
    have an outcome (R not None)."""
    done = sorted((r for r in rows if r.r is not None), key=lambda r: (r.exit_at or r.created_at, r.proposal_id))
    rs = [r.r for r in done if r.r is not None]
    pnls = [r.pnl for r in done if r.pnl is not None]
    holds = [h for h in (r.hold_minutes for r in done) if h is not None]
    wins = sum(1 for x in rs if x > 0)
    losses = sum(1 for x in rs if x < 0)
    return {
        "count": len(done),
        "wins": wins,
        "losses": losses,
        "win_rate": _round(wins / len(rs), 4) if rs else None,
        "avg_r": _round(_mean(rs), 4),
        "total_r": round(sum(rs), 4),
        "avg_pnl": _round(_mean(pnls), 2),
        "total_pnl": round(sum(pnls), 2),
        "max_drawdown": round(max_drawdown(pnls), 2),
        "max_drawdown_r": round(max_drawdown(rs), 4),
        "avg_hold_min": _round(_mean(holds), 1),
    }


def decision_stats(rows: Iterable[Row]) -> dict[str, Any]:
    """How the trader handled proposals that were shown (SHADOW rows are ignored)."""
    shown = [r for r in rows if r.status != "SHADOW"]
    approved = sum(1 for r in shown if r.status in APPROVED_STATUSES)
    rejected = sum(1 for r in shown if r.status == "REJECTED")
    expired = sum(1 for r in shown if r.status == "EXPIRED")
    cancelled = sum(1 for r in shown if r.status == "CANCELLED")
    pending = sum(1 for r in shown if r.status == "PROPOSED")
    decided = approved + rejected + expired
    return {
        "proposed": len(shown),
        "approved": approved,
        "rejected": rejected,
        "expired": expired,
        "cancelled": cancelled,
        "pending": pending,
        "approval_rate": _round(approved / decided, 4) if decided else None,
    }


def _group(rows: list[Row], key: Callable[[Row], Any], fn: Callable[[list[Row]], dict]) -> list[dict]:
    groups: dict[Any, list[Row]] = {}
    for r in rows:
        groups.setdefault(key(r), []).append(r)
    return [{"key": str(k), **fn(v)} for k, v in sorted(groups.items(), key=lambda kv: str(kv[0]))]


GROUPS: dict[str, Callable[[Row], Any]] = {
    "by_day": lambda r: r.day.isoformat(),
    "by_strategy": lambda r: r.strategy,
    "by_side": lambda r: r.side,
}


def actual_stats(rows: list[Row]) -> dict[str, Any]:
    """Executed trades plus decision counts, overall and per day / strategy / side. `rows`
    are every non-shadow proposal; only closed trades contribute outcomes."""
    shown = [r for r in rows if r.status != "SHADOW"]

    def both(rs: list[Row]) -> dict:
        trades = [r for r in rs if r.source == "actual"]
        return {
            **outcome_stats(trades),
            **decision_stats(rs),
            "open": sum(1 for r in rs if r.kind == "open"),
        }

    out: dict[str, Any] = {"overall": both(shown)}
    for name, key in GROUPS.items():
        out[name] = _group(shown, key, both)
    return out


HYPOTHETICAL_KINDS = ("shadow", "rejected", "expired", "cancelled")


def hypothetical_stats(rows: list[Row]) -> dict[str, Any]:
    """What proposals that never traded would have done, overall and per kind (shadow,
    rejected, expired, cancelled), day, strategy and side."""
    rs = [r for r in rows if r.kind in HYPOTHETICAL_KINDS]

    def stats(group: list[Row]) -> dict:
        labeled = [r for r in group if r.source == "hypothetical"]
        skipped: dict[str, int] = {}
        for r in group:
            if r.outcome_status == "skipped":
                skipped[r.skip_reason or "unknown"] = skipped.get(r.skip_reason or "unknown", 0) + 1
        return {
            **outcome_stats(labeled),
            "signals": len(group),
            "unlabeled": sum(1 for r in group if r.outcome_status in (None, "pending")),
            "skipped": skipped,
        }

    out: dict[str, Any] = {"overall": stats(rs), "by_kind": _group(rs, lambda r: r.kind, stats)}
    for name, key in GROUPS.items():
        out[name] = _group(rs, key, stats)
    return out
