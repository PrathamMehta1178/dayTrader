"""Hypothetical outcomes ("what would have happened") for proposals that never traded.

SHADOW signals, rejected, expired and cancelled proposals are labeled with the same net-of-cost
fill simulation as the backtests and research (`backtest.simulate_fill`): enter at the open of
the bar after the signal bar plus slippage, keep the proposal's stop and target, exit on the
first barrier touched (stop wins a bar that touches both), or at the time limit (120 bars, or
5 minutes before the close). Slippage per side comes from the shared cost model
(`costs.DEFAULT_COST`, from the setup's ATR%); stop and time exits pay it, target exits do not.
This turns shadow mode into a forward test.

Labels are computed lazily, once a proposal's session is over, and cached in the
`hypothetical_outcomes` table, so the API only ever reads them. `OutcomeLabeler.run` does the
work (the API runs it in a background task); it is single-flight and loads each symbol-day's
bars once.
"""

from __future__ import annotations

import logging
import threading
import time as _time
from collections.abc import Callable
from datetime import date, datetime, timezone
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
from sqlalchemy import func, select
from sqlalchemy.orm import Session, lazyload, sessionmaker

from ..backtest import simulate_fill
from ..costs import DEFAULT_COST, CostModel
from ..indicators import add_session_columns
from ..proposals.models import HypotheticalOutcome, Proposal
from ..strategies.base import Setup

log = logging.getLogger(__name__)
NY = ZoneInfo("America/New_York")
METHOD = "simulate_fill/v1"
HYPOTHETICAL_STATUSES = ("SHADOW", "REJECTED", "EXPIRED", "CANCELLED")
DEFAULT_BATCH = 500
RETRY_AFTER_S = 600.0


def session_day(p: Proposal) -> date:
    return p.created_at.astimezone(NY).date()


def setup_from_proposal(p: Proposal) -> Setup | None:
    """The signal as the strategy emitted it: signal bar time from the trail, levels from the
    proposal, features (for the ATR-based slippage) from the trail."""
    trail = p.trail or {}
    ts = (trail.get("setup") or {}).get("timestamp")
    if not ts:
        return None
    try:
        stamp = pd.Timestamp(ts)
        stamp = stamp.tz_localize(NY) if stamp.tzinfo is None else stamp.tz_convert(NY)
    except (ValueError, TypeError):
        return None
    feats = {k: v for k, v in (trail.get("features") or {}).items() if isinstance(v, (int, float))}
    return Setup(p.symbol, p.strategy, p.side, stamp, float(p.entry), float(p.stop), float(p.target), features=feats)


def _with_session_columns(bars: pd.DataFrame) -> pd.DataFrame:
    """Add minutes_to_close from the session's own last bar (half days close early), so the
    time exit works without a calendar lookup."""
    df = bars.copy()
    closes = {}
    for d, g in df.groupby(df.index.date):
        closes[d] = (g.index[-1] + pd.Timedelta(minutes=1)).time()
    return add_session_columns(df, closes)


def label(p: Proposal, bars: pd.DataFrame | None, cost: CostModel = DEFAULT_COST) -> dict[str, Any]:
    """Label one proposal against its session's 1-minute bars. Returns the column values for
    a HypotheticalOutcome row: status "ok" with the outcome, or "skipped" with a reason."""
    setup = setup_from_proposal(p)
    if setup is None:
        return {"status": "skipped", "skip_reason": "no_signal_time"}
    if setup.risk_per_share <= 0:
        return {"status": "skipped", "skip_reason": "no_risk"}
    if bars is None or bars.empty:
        return {"status": "skipped", "skip_reason": "no_bars"}
    df = _with_session_columns(bars)
    if setup.timestamp not in df.index:
        return {"status": "skipped", "skip_reason": "no_signal_bar"}
    bps = cost.slippage_bps(setup.features.get("atr_pct"))
    fill = simulate_fill(setup, df, slippage_bps=bps)
    if isinstance(fill, str):
        return {"status": "skipped", "skip_reason": fill, "slippage_bps": bps}
    net_r = fill.pnl_per_share / setup.risk_per_share
    pnl = round(fill.pnl_per_share * p.shares, 2) if p.shares and p.shares > 0 else None

    def utc(ts: pd.Timestamp) -> datetime:
        return pd.Timestamp(ts).tz_convert("UTC").to_pydatetime()

    return {
        "status": "ok",
        "outcome": fill.outcome,
        "entry_at": utc(fill.entry_time),
        "entry_price": round(float(fill.entry_price), 4),
        "exit_at": utc(fill.exit_time),
        "exit_price": round(float(fill.exit_price), 4),
        "net_r": round(float(net_r), 4),
        "pnl": pnl,
        "slippage_bps": round(bps, 3),
    }


BarsLoader = Callable[..., pd.DataFrame]


class OutcomeLabeler:
    """Fills the hypothetical_outcomes cache. Thread-safe and single-flight: a second `run`
    while one is in progress returns at once."""

    def __init__(
        self,
        session_factory: sessionmaker[Session],
        bars_loader: BarsLoader,
        clock: Callable[[], datetime] | None = None,
        cost: CostModel = DEFAULT_COST,
        batch: int = DEFAULT_BATCH,
        retry_after_s: float = RETRY_AFTER_S,
    ):
        self.sf = session_factory
        self.bars_loader = bars_loader
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self.cost = cost
        self.batch = batch
        self.retry_after_s = retry_after_s
        self._lock = threading.Lock()
        self._failed: dict[tuple[str, date], float] = {}  # (symbol, day) -> monotonic time of failure
        self.last_error: str | None = None

    @property
    def running(self) -> bool:
        return self._lock.locked()

    def _today(self) -> date:
        return self.clock().astimezone(NY).date()

    def _missing_query(self, start: datetime | None, end: datetime | None):
        """Never-traded proposals without a cached outcome whose session is over."""
        today_start = datetime.combine(self._today(), datetime.min.time(), NY).astimezone(timezone.utc)
        q = (
            select(Proposal)
            .outerjoin(HypotheticalOutcome, HypotheticalOutcome.proposal_id == Proposal.id)
            .where(
                Proposal.status.in_(HYPOTHETICAL_STATUSES),
                HypotheticalOutcome.proposal_id.is_(None),
                Proposal.created_at < today_start,  # sessions still running wait until they end
            )
        )
        if start is not None:
            q = q.where(Proposal.created_at >= start)
        if end is not None:
            q = q.where(Proposal.created_at < end)
        return q

    def missing(self, s: Session, start: datetime | None = None, end: datetime | None = None, limit: int | None = None) -> list[Proposal]:
        q = self._missing_query(start, end).options(lazyload(Proposal.events), lazyload(Proposal.orders))
        q = q.order_by(Proposal.created_at, Proposal.id)
        if limit is not None:
            q = q.limit(limit)
        return list(s.scalars(q).all())

    def pending_count(self, s: Session, start: datetime | None = None, end: datetime | None = None) -> int:
        """A COUNT query: cheap enough to run on every stats request."""
        return s.scalar(select(func.count()).select_from(self._missing_query(start, end).subquery())) or 0

    def _retry_blocked(self, key: tuple[str, date]) -> bool:
        t = self._failed.get(key)
        return t is not None and _time.monotonic() - t < self.retry_after_s

    def run(self, start: datetime | None = None, end: datetime | None = None) -> dict[str, int]:
        """Label up to `batch` missing proposals. Returns counts (labeled, skipped, failed)."""
        counts = {"labeled": 0, "skipped": 0, "failed": 0}
        if not self._lock.acquire(blocking=False):
            return counts
        try:
            with self.sf() as s:
                todo = self.missing(s, start, end, limit=self.batch)
                groups: dict[tuple[str, date], list[Proposal]] = {}
                for p in todo:
                    groups.setdefault((p.symbol, session_day(p)), []).append(p)
                now = self.clock()
                for key, ps in groups.items():
                    if self._retry_blocked(key):
                        counts["failed"] += len(ps)
                        continue
                    sym, day = key
                    try:
                        bars = self.bars_loader(sym, day, day, feed="sip")
                    except Exception as e:  # no keys, network: try again later
                        self._failed[key] = _time.monotonic()
                        self.last_error = f"bars for {sym} {day}: {e}"[:300]
                        log.warning("event=label_bars_failed symbol=%s day=%s error=%s", sym, day, e)
                        counts["failed"] += len(ps)
                        continue
                    for p in ps:
                        vals = label(p, bars, self.cost)
                        s.add(HypotheticalOutcome(proposal_id=p.id, computed_at=now, method=METHOD, **vals))
                        counts["labeled" if vals["status"] == "ok" else "skipped"] += 1
                    s.commit()
            if counts["failed"] == 0:
                self.last_error = None
            return counts
        finally:
            self._lock.release()

