"""Causal day-level context for the trend and gap strategies (R3).

All columns are prefixed `dc_` so they never collide with `indicators.prepare()` or
`ml.features.add_context_columns()`. Row i depends only on rows <= i of the same day plus
*completed* prior sessions, so the same code is safe for backtests and live scanning.

- dc_prev_close, dc_gap_pct: prior session close and today's opening gap (%).
- dc_adr_pct: average daily range (high-low, % of close) over the prior `adr_days` completed
  sessions. A longer-horizon volatility than the 1-min ATR, used to size stops beyond noise.
- dc_day_open, dc_run_high, dc_run_low: today's open and running high/low (inclusive of bar i).
- dc_ema: EMA of 1-min closes (span `ema_span`), continuous across days.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

MARKER = "dc_adr_pct"


def add_daily_context(df: pd.DataFrame, adr_days: int = 14, ema_span: int = 20) -> pd.DataFrame:
    d = df.index.date
    daily = df.groupby(d).agg(high=("high", "max"), low=("low", "min"), close=("close", "last"))
    daily["range_pct"] = (daily["high"] - daily["low"]) / daily["close"] * 100
    prev_close = daily["close"].shift(1)
    adr = daily["range_pct"].rolling(adr_days, min_periods=5).mean().shift(1)  # completed days only
    key = pd.Series(d, index=df.index)
    df["dc_prev_close"] = key.map(prev_close).astype(float)
    df["dc_adr_pct"] = key.map(adr).astype(float)
    df["dc_day_open"] = df["open"].groupby(d).transform("first")
    df["dc_gap_pct"] = (df["dc_day_open"] - df["dc_prev_close"]) / df["dc_prev_close"] * 100
    df["dc_run_high"] = df["high"].groupby(d).cummax()
    df["dc_run_low"] = df["low"].groupby(d).cummin()
    df["dc_ema"] = df["close"].ewm(span=ema_span, adjust=False).mean()
    return df


def ensure_daily_context(df: pd.DataFrame) -> pd.DataFrame:
    """Return df with dc_ columns (a copy if they had to be added)."""
    if MARKER in df.columns:
        return df
    return add_daily_context(df.copy())


def same_day_shift(s: pd.Series, n: int) -> pd.Series:
    """s shifted by n bars, NaN where the shifted bar is from another day."""
    d = pd.Series(s.index.date, index=s.index)
    return s.shift(n).where(d.shift(n) == d)


def same_day_rolling(s: pd.Series, n: int, how: str) -> pd.Series:
    """Rolling min/max over the last n bars of the same day (inclusive of the current bar)."""
    g = s.groupby(s.index.date)
    r = g.rolling(n, min_periods=1)
    out = r.min() if how == "min" else r.max()
    return out.reset_index(level=0, drop=True).reindex(s.index)


def finite(x) -> bool:
    return x is not None and bool(np.isfinite(x))
