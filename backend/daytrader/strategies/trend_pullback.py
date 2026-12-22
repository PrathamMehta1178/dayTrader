"""Trend pullback on in-play stocks (R3).

The complement of VWAP reversion: instead of fading a stretched stock, join a stock that is
trending today, after it pulls back to its short EMA / VWAP and turns back in the trend direction.

Long (short is the mirror image):
1. In play: relative volume high, and the stock has moved up from today's open by a good share
   of its average daily range (ADR, prior 14 completed days).
2. Trend intact: close above VWAP and above the opening-range high; VWAP rising over 15 minutes.
3. Pullback: in the last few bars the low came back to the EMA(20) / VWAP (within a tolerance),
   at least some minimum depth below the day's high so far, without breaking VWAP by much.
4. Reversal: the bar closes green, above the prior bar's high and above the EMA.
Stop: below the pullback low (plus a buffer), at least max(min % of price, a share of ADR), so
costs stay small in R. Target: `rr` x risk. The labeler's time limit (120 bars) applies.

All signal columns are computed once, vectorized (`signal_frame`); `prefilter` and `evaluate`
read the same columns, so the prefilter is exactly as strict as `evaluate`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .base import CheckList, Setup, Strategy, base_features
from .daily_context import ensure_daily_context, same_day_rolling, same_day_shift

MARKER = "tp_long_ok"


@dataclass
class TrendPullbackParams:
    first_minute: int = 30  # 10:00 ET: the opening range and the day's direction are known
    last_minute: int = 300  # 14:30 ET
    min_minutes_to_close: int = 60
    min_rel_volume: float = 1.5
    min_trend_adr: float = 0.3  # close vs today's open, in ADRs, in the trade direction
    vwap_slope_bars: int = 15
    pullback_bars: int = 6
    min_depth_adr: float = 0.1  # pullback from the day's extreme, in ADRs
    touch_tol_adr: float = 0.05  # pullback low within this of max(EMA, VWAP) (long)
    max_vwap_break_adr: float = 0.1  # pullback may undercut VWAP by at most this
    stop_buffer_adr: float = 0.05
    min_risk_pct: float = 0.5  # stop >= 0.5% of price -> cost ~0.05R or less
    min_risk_adr: float = 0.15
    max_risk_adr: float = 0.6
    min_gap_pct: float = 0.0  # optional: require an opening gap in the trade direction (%)
    rr: float = 2.0


class TrendPullback(Strategy):
    name = "trend_pullback"

    def __init__(self, params: TrendPullbackParams | None = None) -> None:
        self.p = params or TrendPullbackParams()

    # ------------------------------------------------------------------ vectorized signals
    def signal_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        """df plus tp_ columns (a copy). Every column at row i uses rows <= i only."""
        p = self.p
        df = ensure_daily_context(df)
        if df is not None and MARKER in df.columns:
            return df
        out = df.copy()
        adr_px = out["dc_adr_pct"] / 100 * out["dc_prev_close"]
        adr_px = adr_px.where(adr_px > 0)
        prev_high = same_day_shift(out["high"], 1)
        prev_low = same_day_shift(out["low"], 1)
        vwap_then = same_day_shift(out["vwap"], p.vwap_slope_bars)
        pb_low = same_day_rolling(out["low"], p.pullback_bars, "min")
        pb_high = same_day_rolling(out["high"], p.pullback_bars, "max")
        run_high_prev = same_day_shift(out["dc_run_high"], 1)
        run_low_prev = same_day_shift(out["dc_run_low"], 1)
        ema, vwap, close = out["dc_ema"], out["vwap"], out["close"]

        out["tp_adr_px"] = adr_px
        out["tp_trend_long"] = (close - out["dc_day_open"]) / adr_px
        out["tp_trend_short"] = (out["dc_day_open"] - close) / adr_px
        out["tp_slope_long"] = (vwap - vwap_then) / adr_px
        out["tp_slope_short"] = (vwap_then - vwap) / adr_px
        out["tp_pb_low"] = pb_low
        out["tp_pb_high"] = pb_high
        out["tp_depth_long"] = (run_high_prev - pb_low) / adr_px
        out["tp_depth_short"] = (pb_high - run_low_prev) / adr_px
        out["tp_touch_long"] = (pb_low - np.maximum(ema, vwap)) / adr_px  # <= tol
        out["tp_touch_short"] = (np.minimum(ema, vwap) - pb_high) / adr_px  # <= tol
        out["tp_break_long"] = (vwap - pb_low) / adr_px  # <= max_vwap_break
        out["tp_break_short"] = (pb_high - vwap) / adr_px
        out["tp_prev_high"] = prev_high
        out["tp_prev_low"] = prev_low

        # Stop / risk, per side
        entry = close
        stop_l = pb_low - p.stop_buffer_adr * adr_px
        stop_s = pb_high + p.stop_buffer_adr * adr_px
        min_risk = np.maximum(p.min_risk_pct / 100 * entry, p.min_risk_adr * adr_px)
        out["tp_risk_long"] = np.maximum(entry - stop_l, min_risk)
        out["tp_risk_short"] = np.maximum(stop_s - entry, min_risk)

        m, mtc = out["minutes_since_open"], out["minutes_to_close"]
        common = (m >= p.first_minute) & (m <= p.last_minute) & (mtc >= p.min_minutes_to_close) & (adr_px > 0)
        common &= out["rel_volume"] >= p.min_rel_volume
        gap = out["dc_gap_pct"]
        out[MARKER] = (common & self._side_ok(out, "long", gap)).fillna(False).astype(bool)
        out["tp_short_ok"] = (common & self._side_ok(out, "short", gap)).fillna(False).astype(bool)
        return out

    def _side_ok(self, o: pd.DataFrame, side: str, gap: pd.Series) -> pd.Series:
        p = self.p
        long = side == "long"
        sfx = "long" if long else "short"
        ok = (
            (o[f"tp_trend_{sfx}"] >= p.min_trend_adr)
            & ((o["close"] > o["vwap"]) if long else (o["close"] < o["vwap"]))
            & ((o["close"] > o["or_high"]) if long else (o["close"] < o["or_low"]))
            & (o[f"tp_slope_{sfx}"] > 0)
            & (o[f"tp_depth_{sfx}"] >= p.min_depth_adr)
            & (o[f"tp_touch_{sfx}"] <= p.touch_tol_adr)
            & (o[f"tp_break_{sfx}"] <= p.max_vwap_break_adr)
            & (
                ((o["close"] > o["tp_prev_high"]) & (o["close"] > o["open"]) & (o["close"] > o["dc_ema"]))
                if long
                else ((o["close"] < o["tp_prev_low"]) & (o["close"] < o["open"]) & (o["close"] < o["dc_ema"]))
            )
            & (o[f"tp_risk_{sfx}"] <= p.max_risk_adr * o["tp_adr_px"])
        )
        if p.min_gap_pct > 0:
            ok &= (gap >= p.min_gap_pct) if long else (gap <= -p.min_gap_pct)
        return ok

    # ------------------------------------------------------------------ Strategy API
    def scan(self, df, symbol, start=None, use_prefilter=True):
        return super().scan(self.signal_frame(df), symbol, start=start, use_prefilter=use_prefilter)

    def prefilter(self, df: pd.DataFrame) -> np.ndarray:
        s = self.signal_frame(df)
        return (s[MARKER] | s["tp_short_ok"]).to_numpy()

    def evaluate(self, df: pd.DataFrame, i: int, symbol: str) -> Setup | None:
        if MARKER not in df.columns:  # standalone use: compute once on the given (causal) frame
            df = self.signal_frame(df)
        p = self.p
        row = df.iloc[i]
        m, mtc = row["minutes_since_open"], row["minutes_to_close"]
        adr_px = row["tp_adr_px"]
        if not (m >= p.first_minute and m <= p.last_minute and mtc >= p.min_minutes_to_close and adr_px > 0):
            return None
        side = "long" if row["close"] > row["vwap"] else "short"
        long = side == "long"
        sfx = side
        close, vwap, ema = float(row["close"]), float(row["vwap"]), float(row["dc_ema"])
        adr_pct = float(row["dc_adr_pct"])

        c = CheckList()
        c.add("time_window", True, int(m), f"{p.first_minute}-{p.last_minute} min after open, >= {p.min_minutes_to_close} min to close")
        rv = row["rel_volume"]
        c.add("in_play_rel_volume", rv >= p.min_rel_volume, float(rv), f">= {p.min_rel_volume}x",
              "Cumulative volume vs. average at this time of day (prior 10 sessions)")
        tr = row[f"tp_trend_{sfx}"]
        c.add("trend_from_open", tr >= p.min_trend_adr, float(tr), f">= {p.min_trend_adr} ADR {'up' if long else 'down'}",
              f"Move from today's open {row['dc_day_open']:.2f}, ADR {adr_pct:.2f}%")
        if p.min_gap_pct > 0:
            g = row["dc_gap_pct"]
            c.add("gap_with_trend", (g >= p.min_gap_pct) if long else (g <= -p.min_gap_pct), float(g),
                  f"{'>=' if long else '<='} {'' if long else '-'}{p.min_gap_pct}%")
        c.add("vwap_side", (close > vwap) if long else (close < vwap), vwap, f"close {'above' if long else 'below'} VWAP")
        lvl = row["or_high"] if long else row["or_low"]
        c.add("beyond_opening_range", (close > lvl) if long else (close < lvl), float(lvl),
              f"close {'above OR high' if long else 'below OR low'}")
        sl = row[f"tp_slope_{sfx}"]
        c.add("vwap_slope", sl > 0, float(sl), f"VWAP {'rising' if long else 'falling'} over {p.vwap_slope_bars} bars (ADRs > 0)")
        dp = row[f"tp_depth_{sfx}"]
        c.add("pullback_depth", dp >= p.min_depth_adr, float(dp), f">= {p.min_depth_adr} ADR from the day's {'high' if long else 'low'}")
        tch = row[f"tp_touch_{sfx}"]
        c.add("pullback_to_support", tch <= p.touch_tol_adr, float(tch),
              f"{p.pullback_bars}-bar {'low' if long else 'high'} within {p.touch_tol_adr} ADR of EMA {ema:.2f} / VWAP")
        br = row[f"tp_break_{sfx}"]
        c.add("trend_intact", br <= p.max_vwap_break_adr, float(br), f"VWAP undercut <= {p.max_vwap_break_adr} ADR")
        if long:
            rev = close > row["tp_prev_high"] and close > row["open"] and close > ema
            c.add("reversal_bar", rev, close, f"green, > prior high {row['tp_prev_high']:.2f} and > EMA {ema:.2f}")
        else:
            rev = close < row["tp_prev_low"] and close < row["open"] and close < ema
            c.add("reversal_bar", rev, close, f"red, < prior low {row['tp_prev_low']:.2f} and < EMA {ema:.2f}")
        risk = float(row[f"tp_risk_{sfx}"])
        c.add("stop_width", risk <= p.max_risk_adr * adr_px, float(risk / adr_px),
              f"<= {p.max_risk_adr} ADR",
              f"Stop beyond the pullback {'low' if long else 'high'}, at least {p.min_risk_pct}% / {p.min_risk_adr} ADR")
        if not c.all_passed:
            return None

        entry = close
        stop = entry - risk if long else entry + risk
        target = entry + p.rr * risk if long else entry - p.rr * risk
        feats = base_features(row) | {
            "risk_pct": risk / entry * 100,
            "side": 1.0 if long else -1.0,
            "adr_pct": adr_pct,
            "trend_adr": float(tr),
            "gap_pct": float(row["dc_gap_pct"]),
        }
        return Setup(symbol, self.name, side, df.index[i], entry, stop, target, c.items, feats)
