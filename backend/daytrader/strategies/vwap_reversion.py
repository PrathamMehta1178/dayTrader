"""VWAP mean reversion.

Trigger: price stretched far from VWAP (in ATR units) with RSI at an extreme, then a reversal bar.
Stop: beyond the recent swing extreme. Target: VWAP. Requires a minimum reward/risk.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .base import CheckList, Setup, Strategy, base_features


@dataclass
class VWAPParams:
    first_minute: int = 30  # 10:00 ET
    min_minutes_to_close: int = 60  # no new mean-reversion entries in the last hour (half days too)
    min_stretch_atr: float = 3.0
    rsi_oversold: float = 30.0
    rsi_overbought: float = 70.0
    swing_bars: int = 5
    stop_buffer_atr: float = 0.25
    min_rr: float = 1.5


class VWAPReversion(Strategy):
    name = "vwap_reversion"

    def __init__(self, params: VWAPParams | None = None) -> None:
        self.p = params or VWAPParams()

    def evaluate(self, df: pd.DataFrame, i: int, symbol: str) -> Setup | None:
        row = df.iloc[i]
        m = row["minutes_since_open"]
        mtc = row["minutes_to_close"]
        if m < self.p.first_minute or mtc < self.p.min_minutes_to_close or pd.isna(row["atr"]) or row["atr"] <= 0:
            return None
        stretch = (row["close"] - row["vwap"]) / row["atr"]
        if abs(stretch) < self.p.min_stretch_atr:
            return None
        side = "long" if stretch < 0 else "short"

        lo = max(0, i - self.p.swing_bars + 1)
        window = df.iloc[lo : i + 1]
        window = window[window.index.date == df.index[i].date()]

        c = CheckList()
        c.add(
            "stretch_from_vwap",
            True,
            float(stretch),
            f"|stretch| >= {self.p.min_stretch_atr} ATR",
            f"Close is {abs(stretch):.1f} ATRs {'below' if side == 'long' else 'above'} VWAP {row['vwap']:.2f}",
        )
        c.add(
            "time_window",
            True,
            int(m),
            f">= {self.p.first_minute} min after open and >= {self.p.min_minutes_to_close} min before close",
            f"{int(mtc)} min to close",
        )
        if side == "long":
            c.add("rsi_extreme", row["rsi"] <= self.p.rsi_oversold, float(row["rsi"]), f"<= {self.p.rsi_oversold}")
            c.add("reversal_bar", row["close"] > row["open"], float(row["close"] - row["open"]), "green bar (close > open)")
        else:
            c.add("rsi_extreme", row["rsi"] >= self.p.rsi_overbought, float(row["rsi"]), f">= {self.p.rsi_overbought}")
            c.add("reversal_bar", row["close"] < row["open"], float(row["close"] - row["open"]), "red bar (close < open)")

        entry = float(row["close"])
        buf = self.p.stop_buffer_atr * float(row["atr"])
        stop = float(window["low"].min()) - buf if side == "long" else float(window["high"].max()) + buf
        target = float(row["vwap"])
        risk = abs(entry - stop)
        rr = abs(target - entry) / risk if risk > 0 else 0.0
        c.add("reward_risk", rr >= self.p.min_rr, float(rr), f">= {self.p.min_rr}", "Target = VWAP, stop beyond 5-bar swing")
        if not c.all_passed:
            return None

        feats = base_features(row) | {
            "risk_pct": risk / entry * 100,
            "side": 1.0 if side == "long" else -1.0,
            "stretch_atr": float(stretch),
        }
        return Setup(symbol, self.name, side, df.index[i], entry, stop, target, c.items, feats)
