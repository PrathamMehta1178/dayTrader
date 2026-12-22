"""Entry filters that wrap any strategy.

`FilteredStrategy(base, filters)` runs the base strategy unchanged, then asks each filter about the
setup it produced. Every filter adds a Check to the setup's decision trail (name, PASS/FAIL, the
actual value and the threshold), so the trader sees e.g. "trend_day_spy: FAIL, +0.41%, < 0.25%".
The setup fires only if every filter passes. With no filters it is identical to the base strategy.

A filter is a named predicate on (df, i, setup). Filters that need extra columns (day range vs
average daily range, opening gap, SPY context) add them in `prepare(df)`, which is called once
per scan, or lazily from `evaluate()` when the columns are missing (live scanning). Every column is
causal: row i uses rows <= i of the same day plus completed prior days.

Each filter states its prior (why it should help) in its docstring. These were chosen from the
diagnosis in docs/RESEARCH.md *before* testing; see the R2 PR for the pre-registered hypotheses.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import timedelta

import numpy as np
import pandas as pd

from .base import Check, Setup, Strategy


class Filter:
    """Base class. Subclasses implement `check` and, if they need columns, `columns` + `prepare`."""

    name: str = "filter"
    columns: tuple[str, ...] = ()

    def prepare(self, df: pd.DataFrame) -> None:
        """Add the columns this filter needs to df, in place. Default: nothing."""

    def check(self, df: pd.DataFrame, i: int, setup: Setup) -> Check:
        raise NotImplementedError

    def _ensure(self, df: pd.DataFrame) -> None:
        if any(c not in df.columns for c in self.columns):
            self.prepare(df)


def _check(name: str, passed, value, threshold: str, detail: str = "") -> Check:
    if isinstance(value, (float, np.floating)):
        value = round(float(value), 4)
    return Check(name, bool(passed), value, threshold, detail)


def _dir(setup: Setup) -> float:
    return 1.0 if setup.side == "long" else -1.0


# ---------------------------------------------------------------------------------------------
# Causal day-level columns shared by several filters
# ---------------------------------------------------------------------------------------------
def add_day_range_columns(df: pd.DataFrame, adr_days: int = 10) -> None:
    """adr: mean (high - low) of the prior `adr_days` completed sessions (price units).
    day_range_adr: today's range so far / adr. gap_adr: |open - prior close| / adr."""
    d = df.index.date
    daily = df.groupby(d).agg(high=("high", "max"), low=("low", "min"), open=("open", "first"), close=("close", "last"))
    adr = (daily["high"] - daily["low"]).rolling(adr_days, min_periods=3).mean().shift(1)
    prev_close = daily["close"].shift(1)
    day = pd.Series(d, index=df.index)
    adr_row = day.map(adr).to_numpy(dtype=float)
    run_range = (df["high"].groupby(d).cummax() - df["low"].groupby(d).cummin()).to_numpy(dtype=float)
    gap = (daily["open"] - prev_close).abs()
    with np.errstate(divide="ignore", invalid="ignore"):
        df["adr"] = adr_row
        df["day_range_adr"] = np.where(adr_row > 0, run_range / adr_row, np.nan)
        df["gap_adr"] = np.where(adr_row > 0, day.map(gap).to_numpy(dtype=float) / adr_row, np.nan)


# Market (SPY) context, loaded once per process and per date range.
_MARKET_CACHE: dict[tuple, pd.DataFrame] = {}


def load_market(first: pd.Timestamp, last: pd.Timestamp, symbol: str = "SPY") -> pd.DataFrame:
    """Prepared SPY bars covering [first, last] (from the bar cache), columns mkt_vwap_dev_pct,
    mkt_ret_since_open_pct."""
    key = (symbol, first.date(), last.date())
    if key not in _MARKET_CACHE:
        from ..data.calendar import session_closes
        from ..data.historical import get_bars
        from ..indicators import prepare

        start, end = first.date() - timedelta(days=5), last.date()
        bars = get_bars(symbol, start, end)
        if bars.empty:
            _MARKET_CACHE[key] = pd.DataFrame(columns=["mkt_vwap_dev_pct", "mkt_ret_since_open_pct"])
        else:
            m = prepare(bars, closes=session_closes(start, end))
            _MARKET_CACHE[key] = market_columns(m)
    return _MARKET_CACHE[key]


def market_columns(prepared: pd.DataFrame) -> pd.DataFrame:
    d = prepared.index.date
    day_open = prepared["open"].groupby(d).transform("first")
    return pd.DataFrame(
        {
            "mkt_vwap_dev_pct": prepared["vwap_dev_pct"],
            "mkt_ret_since_open_pct": (prepared["close"] - day_open) / day_open * 100,
        },
        index=prepared.index,
    )


def join_market(df: pd.DataFrame, market: pd.DataFrame) -> None:
    """Align market columns to df's timestamps in place; a missing SPY minute carries the last
    SPY value from the same day (never from a prior day)."""
    m = market.reindex(df.index)
    m = m.groupby(df.index.date).ffill()
    for c in m.columns:
        df[c] = m[c].to_numpy()


# ---------------------------------------------------------------------------------------------
# Filters
# ---------------------------------------------------------------------------------------------
@dataclass
class StretchCap(Filter):
    """VWAP reversion: skip extreme stretches. Prior: a stock > ~6 ATR from VWAP is usually on a
    trend day (news, flows), where fading loses (diagnosis: > 5.8 ATR ~ -0.1R)."""

    max_atr: float = 6.0
    name: str = "stretch_cap"

    def check(self, df, i, setup):
        row = df.iloc[i]
        v = abs(float(row["close"] - row["vwap"]) / float(row["atr"])) if row["atr"] > 0 else float("nan")
        return _check(self.name, v <= self.max_atr, v, f"|stretch| <= {self.max_atr} ATR",
                      "Very large stretches tend to be trend days, not overreactions")


@dataclass
class RelVolumeCap(Filter):
    """Skip when relative volume is very high. Prior: heavy volume = information/flows = trend
    day; reversion works better on quiet, overshooting days (diagnosis: high rel vol loses)."""

    max_rel_volume: float = 2.0
    name: str = "rel_volume_cap"

    def check(self, df, i, setup):
        v = df["rel_volume"].iat[i]
        ok = pd.notna(v) and v <= self.max_rel_volume
        return _check(self.name, ok, float(v) if pd.notna(v) else None, f"<= {self.max_rel_volume}x",
                      "Unusually heavy volume suggests a news/trend day")


@dataclass
class SpyTrendFilter(Filter):
    """Don't fade a stock when the market is trending the same way. Prior: a stock stretched
    below VWAP while SPY is also well below its VWAP is riding a market move, which tends to
    persist intraday; an idiosyncratic overshoot is more likely to revert.

    mode="fade": fail if SPY's distance from its VWAP, in the stretch direction, >= max_dev_pct
    (for a long fade the stretch direction is down). mode="align" (for breakouts): pass only
    if SPY is on the trade's side of its VWAP by at least min_dev_pct."""

    max_dev_pct: float = 0.25
    mode: str = "fade"
    min_dev_pct: float = 0.0
    market: pd.DataFrame | None = None  # injected for tests; default loads SPY from the cache
    name: str = "spy_trend"
    columns: tuple[str, ...] = ("mkt_vwap_dev_pct",)

    def prepare(self, df):
        if len(df) == 0:
            df["mkt_vwap_dev_pct"] = np.nan
            return
        m = self.market if self.market is not None else load_market(df.index[0], df.index[-1])
        join_market(df, m[["mkt_vwap_dev_pct"]])

    def check(self, df, i, setup):
        v = df["mkt_vwap_dev_pct"].iat[i]
        if pd.isna(v):
            return _check(self.name, True, None, "n/a", "No SPY bar; filter not applied")
        if self.mode == "align":
            signed = _dir(setup) * float(v)
            return _check(self.name, signed > self.min_dev_pct, float(v),
                          f"SPY {'above' if setup.side == 'long' else 'below'} its VWAP by > {self.min_dev_pct}%",
                          "Trade with the market's direction")
        against = -_dir(setup) * float(v)  # >0: SPY moving the way the stock is stretched
        return _check(self.name, against < self.max_dev_pct, float(v),
                      f"SPY not > {self.max_dev_pct}% {'below' if setup.side == 'long' else 'above'} its VWAP",
                      "Don't fade a stock that is moving with a trending market")


@dataclass
class GapFilter(Filter):
    """Skip big-gap days. Prior: a large opening gap (vs the stock's average daily range) means
    news; news days trend, so fading the move loses."""

    max_gap_adr: float = 0.5
    name: str = "gap_filter"
    columns: tuple[str, ...] = ("gap_adr",)

    def prepare(self, df):
        add_day_range_columns(df)

    def check(self, df, i, setup):
        v = df["gap_adr"].iat[i]
        if pd.isna(v):
            return _check(self.name, True, None, "n/a", "No prior-day history; filter not applied")
        return _check(self.name, v < self.max_gap_adr, float(v), f"|gap| < {self.max_gap_adr} x ADR(10)",
                      "Big gaps are news days, which tend to trend")


@dataclass
class RangeExpansionFilter(Filter):
    """Skip when today's range so far already exceeds the average daily range. Prior: a day
    that has already made more than a normal day's range is an expansion (trend) day; on a
    normal range day a stretch from VWAP is more likely an overshoot."""

    max_range_adr: float = 1.0
    name: str = "range_vs_adr"
    columns: tuple[str, ...] = ("day_range_adr",)

    def prepare(self, df):
        add_day_range_columns(df)

    def check(self, df, i, setup):
        v = df["day_range_adr"].iat[i]
        if pd.isna(v):
            return _check(self.name, True, None, "n/a", "No ADR history; filter not applied")
        return _check(self.name, v < self.max_range_adr, float(v), f"day range so far < {self.max_range_adr} x ADR(10)",
                      "Today has already moved more than a normal day: likely a trend day")


class FilteredStrategy(Strategy):
    """A base strategy plus entry filters. Keeps the base strategy's name and prefilter."""

    def __init__(self, base: Strategy, filters: list[Filter] | None = None, name: str | None = None) -> None:
        self.base = base
        self.filters = list(filters or [])
        self.name = name or base.name

    def prefilter(self, df: pd.DataFrame) -> np.ndarray:
        return self.base.prefilter(df)

    def _prepare(self, df: pd.DataFrame) -> None:
        for f in self.filters:
            f._ensure(df)

    def evaluate(self, df: pd.DataFrame, i: int, symbol: str) -> Setup | None:
        s = self.base.evaluate(df, i, symbol)
        if s is None or not self.filters:
            return s
        self._prepare(df)
        checks = [f.check(df, i, s) for f in self.filters]
        if not all(c.passed for c in checks):
            return None
        return replace(s, strategy=self.name, checks=s.checks + checks)

    def scan(self, df, symbol, start=None, use_prefilter=True):
        if self.filters:
            df = df.copy()
            self._prepare(df)
        return super().scan(df, symbol, start=start, use_prefilter=use_prefilter)
