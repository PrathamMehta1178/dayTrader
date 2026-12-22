"""Failed opening-range breakout fade.

Prior: when price breaks out of the opening range and then closes back inside it, the breakout
buyers (sellers) are trapped and their stops sit beyond the breakout extreme, which pushes price
back toward the middle of the range. Trigger: the first close back inside the range after an
earlier close beyond it today. Stop: beyond the breakout extreme (with an ATR buffer and the
same minimum-risk floors as VWAP reversion). Target: the opening-range midpoint.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .base import CheckList, Setup, Strategy, base_features


@dataclass
class ORBFadeParams:
    or_minutes: int = 15
    last_entry_minute: int = 150  # 12:00 ET
    min_minutes_to_close: int = 60
    stop_buffer_atr: float = 0.25
    min_risk_atr: float = 1.5
    min_risk_pct: float = 0.25
    min_or_width_pct: float = 0.25
    max_or_width_pct: float = 2.5
    min_rr: float = 1.0


class FailedBreakoutFade(Strategy):
    name = "orb_fade"

    def __init__(self, params: ORBFadeParams | None = None) -> None:
        self.p = params or ORBFadeParams()

    def prefilter(self, df: pd.DataFrame) -> np.ndarray:
        same_day = np.r_[False, df.index.date[1:] == df.index.date[:-1]]
        m = df["minutes_since_open"]
        pc = df["close"].shift(1)
        back_in = ((df["close"] <= df["or_high"]) & (pc > df["or_high"])) | ((df["close"] >= df["or_low"]) & (pc < df["or_low"]))
        ok = df["or_high"].notna() & (m > self.p.or_minutes) & (m <= self.p.last_entry_minute) & back_in
        return same_day & ok.fillna(False).to_numpy()

    def evaluate(self, df: pd.DataFrame, i: int, symbol: str) -> Setup | None:
        if i < 1 or df.index[i].date() != df.index[i - 1].date():
            return None
        row, prev = df.iloc[i], df.iloc[i - 1]
        if pd.isna(row["or_high"]) or pd.isna(prev["or_high"]) or pd.isna(row["atr"]) or row["atr"] <= 0:
            return None
        m, mtc = row["minutes_since_open"], row["minutes_to_close"]
        if m <= self.p.or_minutes or m > self.p.last_entry_minute or mtc < self.p.min_minutes_to_close:
            return None
        if prev["close"] > row["or_high"] and row["close"] <= row["or_high"]:
            side = "short"
        elif prev["close"] < row["or_low"] and row["close"] >= row["or_low"]:
            side = "long"
        else:
            return None

        day = df.index[i].date()
        lo_i = int(df.index.searchsorted(pd.Timestamp(day, tz=df.index.tz)))
        today = df.iloc[lo_i : i + 1]
        after_or = today[today["minutes_since_open"] >= self.p.or_minutes]
        atr = float(row["atr"])
        entry = float(row["close"])
        buf = self.p.stop_buffer_atr * atr
        extreme = float(after_or["high"].max()) + buf if side == "short" else float(after_or["low"].min()) - buf
        min_risk = max(self.p.min_risk_atr * atr, self.p.min_risk_pct / 100 * entry)
        risk = max(abs(extreme - entry), min_risk)
        stop = entry + risk if side == "short" else entry - risk
        target = float((row["or_high"] + row["or_low"]) / 2)
        rr = (entry - target) / risk if side == "short" else (target - entry) / risk

        c = CheckList()
        level = row["or_high"] if side == "short" else row["or_low"]
        c.add("failed_breakout", True, entry, f"close back {'below OR high' if side == 'short' else 'above OR low'} {level:.2f}",
              "Previous bar closed outside the opening range; this bar closed back inside")
        c.add("time_window", True, int(m), f"{self.p.or_minutes}-{self.p.last_entry_minute} min after open")
        w = row["or_width_pct"]
        c.add("range_width", self.p.min_or_width_pct <= w <= self.p.max_or_width_pct, float(w),
              f"{self.p.min_or_width_pct}%-{self.p.max_or_width_pct}%")
        c.add("reward_risk", rr >= self.p.min_rr, float(rr), f">= {self.p.min_rr}",
              "Target = opening-range midpoint; stop beyond the breakout extreme")
        if not c.all_passed:
            return None
        feats = base_features(row) | {"risk_pct": risk / entry * 100, "side": 1.0 if side == "long" else -1.0}
        return Setup(symbol, self.name, side, df.index[i], entry, stop, target, c.items, feats)
