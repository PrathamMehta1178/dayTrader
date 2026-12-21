"""Causal intraday indicators on 1-minute bars.

Input: DataFrame indexed by tz-aware America/New_York timestamps, regular hours only,
columns open/high/low/close/volume, possibly spanning many days. Every column added here
at row i depends only on rows <= i (plus fully-elapsed earlier windows), so the same
code is safe for backtests and live scanning.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

OPEN_MINUTE = 9 * 60 + 30
REGULAR_CLOSE_MINUTE = 16 * 60


def _dates(df: pd.DataFrame) -> np.ndarray:
    return df.index.date


def add_session_columns(df: pd.DataFrame, closes: dict | None = None) -> pd.DataFrame:
    """minutes_since_open, and minutes_to_close using each day's actual close
    (`closes`: date -> datetime.time, from the market calendar; default 16:00)."""
    bar_min = df.index.hour * 60 + df.index.minute
    df["minutes_since_open"] = bar_min - OPEN_MINUTE
    closes = closes or {}
    close_min = pd.Series(df.index.date).map(
        lambda d: closes[d].hour * 60 + closes[d].minute if d in closes else REGULAR_CLOSE_MINUTE
    ).to_numpy()
    df["minutes_to_close"] = close_min - bar_min
    return df


def add_vwap(df: pd.DataFrame) -> pd.DataFrame:
    d = _dates(df)
    tp = (df["high"] + df["low"] + df["close"]) / 3
    pv = (tp * df["volume"]).groupby(d).cumsum()
    vol = df["volume"].groupby(d).cumsum()
    df["vwap"] = pv / vol.replace(0, np.nan)
    df["vwap_dev_pct"] = (df["close"] - df["vwap"]) / df["vwap"] * 100
    return df


def add_atr(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    d = _dates(df)
    prev_close = df["close"].groupby(d).shift(1)
    tr = pd.concat(
        [df["high"] - df["low"], (df["high"] - prev_close).abs(), (df["low"] - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    df["atr"] = tr.ewm(alpha=1 / period, adjust=False).mean()
    df["atr_pct"] = df["atr"] / df["close"] * 100
    return df


def add_rsi(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    delta = df["close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    df["rsi"] = (100 - 100 / (1 + rs)).fillna(100.0).where(loss.notna())
    return df


def add_opening_range(df: pd.DataFrame, minutes: int = 15) -> pd.DataFrame:
    """or_high / or_low are NaN until the opening range has fully elapsed."""
    d = _dates(df)
    in_or = df["minutes_since_open"] < minutes
    or_high = df["high"].where(in_or).groupby(d).transform("max")
    or_low = df["low"].where(in_or).groupby(d).transform("min")
    df["or_high"] = or_high.where(~in_or)
    df["or_low"] = or_low.where(~in_or)
    df["or_width_pct"] = (df["or_high"] - df["or_low"]) / df["or_low"] * 100
    return df


def add_relative_volume(df: pd.DataFrame, lookback_days: int = 10) -> pd.DataFrame:
    """Today's cumulative volume vs. the average cumulative volume at the same
    minute over the prior `lookback_days` sessions."""
    d = _dates(df)
    tod = df.index.time
    cumvol = df["volume"].groupby(d).cumsum()
    frame = pd.DataFrame({"d": d, "t": tod, "cv": cumvol.to_numpy()})
    pivot = frame.pivot_table(index="d", columns="t", values="cv").sort_index()
    pivot = pivot.ffill(axis=1)  # fill minutes with no trades within a day
    avg = pivot.rolling(lookback_days, min_periods=3).mean().shift(1)
    stacked = avg.stack(future_stack=True)
    key = pd.MultiIndex.from_arrays([d, tod])
    baseline = stacked.reindex(key).to_numpy()
    df["rel_volume"] = cumvol.to_numpy() / np.where(baseline > 0, baseline, np.nan)
    return df


def prepare(df: pd.DataFrame, or_minutes: int = 15, closes: dict | None = None) -> pd.DataFrame:
    """Add all indicator columns. Returns a new DataFrame. `closes` maps date -> close time
    for early-close days (from data.calendar.session_closes)."""
    out = df.copy()
    add_session_columns(out, closes)
    add_vwap(out)
    add_atr(out)
    add_rsi(out)
    add_opening_range(out, or_minutes)
    add_relative_volume(out)
    return out
