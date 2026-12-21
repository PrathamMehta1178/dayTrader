"""Opening Range Breakout.

Trigger: first close beyond the opening-range high (long) or low (short) after the range is set.
Confirmations: relative volume, price on the right side of VWAP, a sane range width, time window.
Stop: opening-range midpoint. Target: `rr` multiples of risk.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .base import CheckList, Setup, Strategy, base_features


@dataclass
class ORBParams:
    or_minutes: int = 15
    last_entry_minute: int = 120  # 11:30 ET
    min_rel_volume: float = 1.5
    min_or_width_pct: float = 0.25
    max_or_width_pct: float = 2.5
    rr: float = 2.0


class OpeningRangeBreakout(Strategy):
    name = "orb"

    def __init__(self, params: ORBParams | None = None) -> None:
        self.p = params or ORBParams()

    def prefilter(self, df: pd.DataFrame) -> np.ndarray:
        same_day = np.r_[False, df.index.date[1:] == df.index.date[:-1]]
        m = df["minutes_since_open"]
        prev_close = df["close"].shift(1)
        prev_hi = df["or_high"].shift(1).fillna(df["or_high"])
        prev_lo = df["or_low"].shift(1).fillna(df["or_low"])
        cross = ((df["close"] > df["or_high"]) & (prev_close <= prev_hi)) | (
            (df["close"] < df["or_low"]) & (prev_close >= prev_lo)
        )
        ok = df["or_high"].notna() & (m >= self.p.or_minutes) & (m <= self.p.last_entry_minute) & cross
        return same_day & ok.to_numpy()

    def evaluate(self, df: pd.DataFrame, i: int, symbol: str) -> Setup | None:
        row, prev = df.iloc[i], df.iloc[i - 1]
        if df.index[i].date() != df.index[i - 1].date() or pd.isna(row["or_high"]):
            return None
        m = row["minutes_since_open"]
        if m < self.p.or_minutes or m > self.p.last_entry_minute:
            return None

        prev_or_high = prev["or_high"] if pd.notna(prev["or_high"]) else row["or_high"]
        prev_or_low = prev["or_low"] if pd.notna(prev["or_low"]) else row["or_low"]
        if row["close"] > row["or_high"] and prev["close"] <= prev_or_high:
            side = "long"
        elif row["close"] < row["or_low"] and prev["close"] >= prev_or_low:
            side = "short"
        else:
            return None

        c = CheckList()
        level = row["or_high"] if side == "long" else row["or_low"]
        c.add(
            "breakout",
            True,
            float(row["close"]),
            f"{'>' if side == 'long' else '<'} OR {'high' if side == 'long' else 'low'} {level:.2f}",
            f"First close beyond the {self.p.or_minutes}-min opening range",
        )
        c.add("time_window", True, int(m), f"{self.p.or_minutes}-{self.p.last_entry_minute} min after open")
        rv = row["rel_volume"]
        c.add(
            "relative_volume",
            pd.notna(rv) and rv >= self.p.min_rel_volume,
            float(rv) if pd.notna(rv) else None,
            f">= {self.p.min_rel_volume}x",
            "Cumulative volume vs. average at this time of day (prior 10 sessions)",
        )
        vwap_ok = row["close"] > row["vwap"] if side == "long" else row["close"] < row["vwap"]
        c.add(
            "vwap_side",
            vwap_ok,
            float(row["vwap"]),
            f"close {'above' if side == 'long' else 'below'} VWAP",
        )
        w = row["or_width_pct"]
        c.add(
            "range_width",
            self.p.min_or_width_pct <= w <= self.p.max_or_width_pct,
            float(w),
            f"{self.p.min_or_width_pct}%-{self.p.max_or_width_pct}%",
            "Too tight = noise, too wide = stop too far",
        )
        if not c.all_passed:
            return None

        entry = float(row["close"])
        stop = float((row["or_high"] + row["or_low"]) / 2)
        risk = abs(entry - stop)
        target = entry + self.p.rr * risk if side == "long" else entry - self.p.rr * risk
        feats = base_features(row) | {"risk_pct": risk / entry * 100, "side": 1.0 if side == "long" else -1.0}
        return Setup(symbol, self.name, side, df.index[i], entry, stop, target, c.items, feats)
