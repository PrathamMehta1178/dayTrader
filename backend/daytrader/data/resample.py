"""Higher-timeframe views of 1-minute regular-hours bars, all causal.

- `resample_bars`: N-minute OHLCV bars, buckets anchored at the 09:30 open and labeled by their
  LAST minute (09:30-09:34 -> 09:34 for N=5), so a bucket's label is the 1-minute bar at whose
  close the bucket is complete. Signals on the resampled frame map 1:1 to a 1-minute timestamp.
- `higher_tf_atr`: ATR of N-minute bars, as known at each 1-minute bar (last completed bucket).
- `prior_daily_range`: average high-low range of the prior `n` completed sessions (ADR), per bar.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

OPEN_MINUTE = 9 * 60 + 30
OHLCV = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}


def _bucket_labels(index: pd.DatetimeIndex, minutes: int) -> pd.DatetimeIndex:
    """Nominal label (last minute) of the N-minute bucket each 1-minute bar belongs to."""
    since_open = index.hour * 60 + index.minute - OPEN_MINUTE
    end = (since_open // minutes) * minutes + minutes - 1
    day_open = index.normalize() + pd.Timedelta(minutes=OPEN_MINUTE)
    return day_open + pd.to_timedelta(end, unit="min")


def resample_bars(df: pd.DataFrame, minutes: int) -> pd.DataFrame:
    """N-minute OHLCV bars labeled by the bucket's nominal last minute (see module doc)."""
    if minutes == 1:
        return df[list(OHLCV)].copy()
    labels = _bucket_labels(df.index, minutes)
    out = df[list(OHLCV)].groupby(labels).agg(OHLCV)
    out.index.name = df.index.name
    return out


def complete_at(df: pd.DataFrame, minutes: int) -> pd.Series:
    """For each N-minute bucket label, the 1-minute timestamp at which it is known: the label
    itself if that bar exists, else the bucket's last actual bar (missing minutes or an early
    close). Indexed by bucket label."""
    labels = _bucket_labels(df.index, minutes)
    return pd.Series(df.index, index=df.index).groupby(labels).max()


def higher_tf_atr(df: pd.DataFrame, minutes: int, period: int = 14) -> pd.Series:
    """ATR (Wilder EMA of true range, prior close within the same day) of N-minute bars,
    aligned to the 1-minute index: at each bar, the value of the last COMPLETED bucket."""
    r = resample_bars(df, minutes)
    d = r.index.date
    prev_close = r["close"].groupby(d).shift(1)
    tr = pd.concat(
        [r["high"] - r["low"], (r["high"] - prev_close).abs(), (r["low"] - prev_close).abs()], axis=1
    ).max(axis=1)
    atr = tr.ewm(alpha=1 / period, adjust=False).mean()
    known = complete_at(df, minutes)
    s = pd.Series(atr.to_numpy(), index=pd.DatetimeIndex(known.reindex(atr.index).to_numpy()))
    return s.reindex(df.index).ffill()


def prior_daily_range(df: pd.DataFrame, n: int = 14) -> pd.Series:
    """Mean (high - low) of the prior `n` completed sessions, aligned to every 1-minute bar.
    NaN until at least 3 prior sessions exist."""
    d = df.index.date
    daily = df.groupby(d).agg(high=("high", "max"), low=("low", "min"))
    adr = (daily["high"] - daily["low"]).rolling(n, min_periods=3).mean().shift(1)
    return pd.Series(np.asarray(pd.Series(d).map(adr), dtype=float), index=df.index)
