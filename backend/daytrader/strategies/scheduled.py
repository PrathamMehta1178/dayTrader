"""Scheduled entry: a candidate grid instead of a rule (R7, #55).

Not a trading strategy on its own. It emits a long AND a short candidate for every symbol at fixed
times of day (10:00..14:30 ET, every `slot_minutes`), with a fixed, cost-aware bracket, so that a
model can *find* setups among all of them rather than grade rule-based ones.

Bracket (same for both sides):
- stop distance = `stop_atr` x ATR of 15-minute bars. The 15-minute bars are built from 1-minute data
  aligned to the open (9:30, 9:45, ...); only buckets that are complete at the signal bar are used,
  and the ATR is a simple mean of the last `atr_bars` complete buckets (prior days included, so it
  is warm at 10:00). True range uses the previous bucket's close from the same day only (no
  overnight gaps).
- floored so that the expected cost (entry + stop/time exit slippage, `cost` model) is at most
  `max_cost_r` R.
- target `rr` x risk; the label / fill horizon is `max_bars` minutes and everything is flat by
  5 minutes before the close (the labeler's rule). Slots with fewer than `min_minutes_to_close`
  minutes left are skipped (early-close days).

Entry, as everywhere, is at the next bar's open via `backtest.simulate_fill`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..costs import DEFAULT_COST, CostModel
from .base import Setup, Strategy, base_features

MARKER = "sg_slot"
BUCKET_MINUTES = 15


@dataclass
class ScheduledParams:
    first_minute: int = 30  # 10:00 ET
    last_minute: int = 300  # 14:30 ET
    slot_minutes: int = 30
    atr_bars: int = 14  # 15-minute buckets
    stop_atr: float = 1.0
    rr: float = 2.0
    max_bars: int = 60
    min_minutes_to_close: int = 65
    max_cost_r: float = 0.05
    cost: CostModel = field(default_factory=lambda: DEFAULT_COST)


def add_atr15(df: pd.DataFrame, atr_bars: int = 14) -> pd.Series:
    """Causal ATR of 15-minute buckets, in price units, for every 1-minute row.

    Row i sees only buckets that ended at or before row i's bar (its own, still forming, bucket
    is excluded), so the value is constant within a bucket and known at its first minute."""
    d = df.index.date
    b = (df["minutes_since_open"].to_numpy() // BUCKET_MINUTES).astype(int)
    key = pd.MultiIndex.from_arrays([d, b], names=["d", "b"])
    g = pd.DataFrame({"high": df["high"].to_numpy(), "low": df["low"].to_numpy(), "close": df["close"].to_numpy()},
                     index=key).groupby(level=[0, 1], sort=True)
    bk = g.agg({"high": "max", "low": "min", "close": "last"})
    prev_close = bk["close"].groupby(level=0).shift(1)  # same day only
    tr = pd.concat([bk["high"] - bk["low"], (bk["high"] - prev_close).abs(), (bk["low"] - prev_close).abs()],
                   axis=1).max(axis=1)
    atr = tr.rolling(atr_bars, min_periods=atr_bars).mean().shift(1)  # complete buckets only
    return pd.Series(atr.reindex(key).to_numpy(), index=df.index)


class ScheduledEntry(Strategy):
    name = "scheduled"

    def __init__(self, params: ScheduledParams | None = None) -> None:
        self.p = params or ScheduledParams()

    # ------------------------------------------------------------------ vectorized grid
    def grid_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        """df plus sg_ columns (a copy): sg_slot (bool), sg_atr15, sg_risk (price units)."""
        if MARKER in df.columns:
            return df
        p = self.p
        out = df.copy()
        m, mtc = out["minutes_since_open"], out["minutes_to_close"]
        atr15 = add_atr15(out, p.atr_bars)
        bps = np.array([p.cost.slippage_bps(a) for a in out["atr_pct"].to_numpy(dtype=float)])
        floor = 2 * bps / 1e4 / p.max_cost_r * out["close"]
        risk = np.maximum(p.stop_atr * atr15, floor)
        out["sg_atr15"] = atr15
        out["sg_slip_bps"] = bps
        out["sg_risk"] = risk
        on_grid = (m >= p.first_minute) & (m <= p.last_minute) & ((m - p.first_minute) % p.slot_minutes == 0)
        out[MARKER] = (on_grid & (mtc >= p.min_minutes_to_close) & (risk > 0) & atr15.notna()).fillna(False).astype(bool)
        return out

    def prefilter(self, df: pd.DataFrame) -> np.ndarray:
        return self.grid_frame(df)[MARKER].to_numpy()

    def candidates(self, df: pd.DataFrame, i: int, symbol: str) -> list[Setup]:
        """Both sides at bar i (empty if i is not a grid slot)."""
        if MARKER not in df.columns:
            df = self.grid_frame(df)
        row = df.iloc[i]
        if not bool(row[MARKER]):
            return []
        entry, risk = float(row["close"]), float(row["sg_risk"])
        feats = base_features(row) | {"risk_pct": risk / entry * 100, "atr15_pct": float(row["sg_atr15"]) / entry * 100}
        out = []
        for side, sign in (("long", 1.0), ("short", -1.0)):
            out.append(Setup(symbol, self.name, side, df.index[i], entry, entry - sign * risk,
                             entry + sign * self.p.rr * risk, [], dict(feats, side=sign)))
        return out

    def evaluate(self, df: pd.DataFrame, i: int, symbol: str) -> Setup | None:
        c = self.candidates(df, i, symbol)
        return c[0] if c else None

    def scan(self, df, symbol, start=None, use_prefilter=True):
        """Every grid candidate, both sides (the base class keeps one per day and side)."""
        g = self.grid_frame(df)
        first = 0 if start is None else int(g.index.searchsorted(start))
        idx = np.flatnonzero(g[MARKER].to_numpy()) if use_prefilter else np.arange(len(g))
        out: list[Setup] = []
        for i in idx[idx >= max(first, 1)]:
            out.extend(self.candidates(g, int(i), symbol))
        return out
