"""VWAP mean reversion.

Trigger: price stretched far from VWAP (in ATR units) with RSI at an extreme, then a reversal bar.
Stop: beyond the recent swing extreme. Target: VWAP. Requires a minimum reward/risk.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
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
    min_risk_atr: float = 1.5  # stop at least this many 1-min ATRs away (beyond bar noise)
    min_risk_pct: float = 0.25  # ...and at least this % of price
    min_body_atr: float = 0.2  # reversal bar body must be meaningful, not a doji
    min_rr: float = 1.5


class VWAPReversion(Strategy):
    name = "vwap_reversion"

    def __init__(self, params: VWAPParams | None = None) -> None:
        self.p = params or VWAPParams()

    def prefilter(self, df: pd.DataFrame) -> np.ndarray:
        atr = df["atr"]
        stretch = (df["close"] - df["vwap"]) / atr
        ok = (
            (df["minutes_since_open"] >= self.p.first_minute)
            & (df["minutes_to_close"] >= self.p.min_minutes_to_close)
            & (atr > 0)
            & (stretch.abs() >= self.p.min_stretch_atr)
        )
        # Necessary conditions from evaluate(): RSI extreme and a reversal bar on the fade side.
        # Same arithmetic as evaluate(), so it never rejects a bar evaluate() would accept.
        body = df["close"] - df["open"]
        min_body = self.p.min_body_atr * atr
        long_ok = (stretch < 0) & (df["rsi"] <= self.p.rsi_oversold) & (body >= min_body)
        short_ok = (stretch > 0) & (df["rsi"] >= self.p.rsi_overbought) & (df["open"] - df["close"] >= min_body)
        ok = ok & (long_ok | short_ok)
        return ok.fillna(False).to_numpy()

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

        atr = float(row["atr"])
        min_body = self.p.min_body_atr * atr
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
            c.add(
                "reversal_bar",
                row["close"] - row["open"] >= min_body,
                float(row["close"] - row["open"]),
                f"green body >= {min_body:.3f} ({self.p.min_body_atr} ATR)",
            )
        else:
            c.add("rsi_extreme", row["rsi"] >= self.p.rsi_overbought, float(row["rsi"]), f">= {self.p.rsi_overbought}")
            c.add(
                "reversal_bar",
                row["open"] - row["close"] >= min_body,
                float(row["close"] - row["open"]),
                f"red body >= {min_body:.3f} ({self.p.min_body_atr} ATR)",
            )

        entry = float(row["close"])
        buf = self.p.stop_buffer_atr * atr
        swing_stop = float(window["low"].min()) - buf if side == "long" else float(window["high"].max()) + buf
        min_risk = max(self.p.min_risk_atr * atr, self.p.min_risk_pct / 100 * entry)
        risk = max(abs(entry - swing_stop), min_risk)
        stop = entry - risk if side == "long" else entry + risk
        target = float(row["vwap"])
        rr = abs(target - entry) / risk
        c.add(
            "reward_risk",
            rr >= self.p.min_rr,
            float(rr),
            f">= {self.p.min_rr}",
            f"Target = VWAP; stop = wider of 5-bar swing or {self.p.min_risk_atr} ATR / {self.p.min_risk_pct}% of price",
        )
        if not c.all_passed:
            return None

        feats = base_features(row) | {
            "risk_pct": risk / entry * 100,
            "side": 1.0 if side == "long" else -1.0,
            "stretch_atr": float(stretch),
        }
        return Setup(symbol, self.name, side, df.index[i], entry, stop, target, c.items, feats)
