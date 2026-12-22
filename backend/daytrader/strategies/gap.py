"""Gap plays on large opening gaps (R3).

Only days where the stock opened with a large gap vs. the prior close (at least `min_gap_pct`
and at least `min_gap_adr` x its average daily range) and is in play (relative volume).

mode="go" (gap-and-go, trade WITH the gap; gap up -> long):
  first close beyond the opening-range extreme in the gap direction, price on the gap side of
  VWAP, and the gap never filled so far today. Stop: the far side of the opening range (plus a
  buffer), clipped to [min risk, max_risk_adr x ADR]. Target: `rr` x risk.
mode="fill" (gap fade, trade AGAINST the gap; gap up -> short):
  first close back through the opening-range extreme against the gap, on the far side of VWAP,
  with most of the gap still unfilled. Stop: beyond the day's extreme so far (plus a buffer),
  at least the min risk. Target: the prior close (the gap fill). Requires reward:risk >= min_rr.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from .base import CheckList, Setup, Strategy, base_features
from .daily_context import ensure_daily_context, same_day_shift


@dataclass
class GapParams:
    mode: Literal["go", "fill"] = "go"
    min_gap_pct: float = 1.5
    min_gap_adr: float = 0.3
    first_minute: int = 15  # opening range (15 min) set
    last_minute: int = 120  # 11:30 ET
    min_rel_volume: float = 2.0
    stop_buffer_adr: float = 0.05
    min_risk_pct: float = 0.5
    min_risk_adr: float = 0.15
    max_risk_adr: float = 0.6
    rr: float = 2.0  # go mode
    min_rr: float = 1.0  # fill mode
    max_fill_frac: float = 0.5  # fill mode: at most this share of the gap already filled at entry


class GapPlay(Strategy):
    def __init__(self, params: GapParams | None = None) -> None:
        self.p = params or GapParams()
        self.name = f"gap_{self.p.mode}"
        self._marker = f"{self.name}_long_ok"

    def signal_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        p = self.p
        df = ensure_daily_context(df)
        if self._marker in df.columns:
            return df
        o = df.copy()
        k = self.name
        adr_px = o["dc_adr_pct"] / 100 * o["dc_prev_close"]
        adr_px = adr_px.where(adr_px > 0)
        gap = o["dc_gap_pct"]
        gap_adr = gap / o["dc_adr_pct"]
        close, pc = o["close"], o["dc_prev_close"]
        prev_close_bar = same_day_shift(close, 1)
        prev_orh = same_day_shift(o["or_high"], 1).fillna(o["or_high"])
        prev_orl = same_day_shift(o["or_low"], 1).fillna(o["or_low"])
        up_cross = (close > o["or_high"]) & (prev_close_bar <= prev_orh)
        dn_cross = (close < o["or_low"]) & (prev_close_bar >= prev_orl)
        gap_up, gap_dn = gap > 0, gap < 0
        # Share of the gap filled at the most extreme point so far today (0 = untouched, >= 1 filled)
        filled_up = (o["dc_day_open"] - o["dc_run_low"]) / (o["dc_day_open"] - pc)
        filled_dn = (o["dc_run_high"] - o["dc_day_open"]) / (pc - o["dc_day_open"])
        o[f"{k}_adr_px"] = adr_px
        o[f"{k}_gap_adr"] = gap_adr
        o[f"{k}_filled"] = np.where(gap_up, filled_up, filled_dn)
        o[f"{k}_cross_up"] = up_cross.fillna(False)
        o[f"{k}_cross_dn"] = dn_cross.fillna(False)

        buf = p.stop_buffer_adr * adr_px
        min_risk = np.maximum(p.min_risk_pct / 100 * close, p.min_risk_adr * adr_px)
        if p.mode == "go":
            raw_l = close - (o["or_low"] - buf)
            raw_s = (o["or_high"] + buf) - close
            o[f"{k}_risk_long"] = np.minimum(np.maximum(raw_l, min_risk), p.max_risk_adr * adr_px)
            o[f"{k}_risk_short"] = np.minimum(np.maximum(raw_s, min_risk), p.max_risk_adr * adr_px)
            o[f"{k}_target_long"] = close + p.rr * o[f"{k}_risk_long"]
            o[f"{k}_target_short"] = close - p.rr * o[f"{k}_risk_short"]
        else:
            o[f"{k}_risk_long"] = np.maximum(close - (o["dc_run_low"] - buf), min_risk)
            o[f"{k}_risk_short"] = np.maximum((o["dc_run_high"] + buf) - close, min_risk)
            o[f"{k}_target_long"] = pc
            o[f"{k}_target_short"] = pc
        o[f"{k}_rr_long"] = (o[f"{k}_target_long"] - close) / o[f"{k}_risk_long"]
        o[f"{k}_rr_short"] = (close - o[f"{k}_target_short"]) / o[f"{k}_risk_short"]

        m, mtc = o["minutes_since_open"], o["minutes_to_close"]
        common = (
            (m >= p.first_minute) & (m <= p.last_minute) & (mtc >= 60) & (adr_px > 0)
            & (gap.abs() >= p.min_gap_pct) & (gap_adr.abs() >= p.min_gap_adr)
            & (o["rel_volume"] >= p.min_rel_volume)
        )
        if p.mode == "go":
            long_ok = gap_up & up_cross & (close > o["vwap"]) & (o[f"{k}_filled"] < 1)
            short_ok = gap_dn & dn_cross & (close < o["vwap"]) & (o[f"{k}_filled"] < 1)
        else:
            # fade: gap down -> long, gap up -> short
            long_ok = gap_dn & up_cross & (close > o["vwap"]) & (o[f"{k}_filled"] <= p.max_fill_frac)
            short_ok = gap_up & dn_cross & (close < o["vwap"]) & (o[f"{k}_filled"] <= p.max_fill_frac)
            long_ok &= o[f"{k}_rr_long"] >= p.min_rr
            short_ok &= o[f"{k}_rr_short"] >= p.min_rr
        o[self._marker] = (common & long_ok).fillna(False).astype(bool)
        o[f"{k}_short_ok"] = (common & short_ok).fillna(False).astype(bool)
        return o

    def scan(self, df, symbol, start=None, use_prefilter=True):
        return super().scan(self.signal_frame(df), symbol, start=start, use_prefilter=use_prefilter)

    def prefilter(self, df: pd.DataFrame) -> np.ndarray:
        s = self.signal_frame(df)
        return (s[self._marker] | s[f"{self.name}_short_ok"]).to_numpy()

    def evaluate(self, df: pd.DataFrame, i: int, symbol: str) -> Setup | None:
        if self._marker not in df.columns:
            df = self.signal_frame(df)
        p, k = self.p, self.name
        row = df.iloc[i]
        m, mtc = row["minutes_since_open"], row["minutes_to_close"]
        adr_px, gap = row[f"{k}_adr_px"], row["dc_gap_pct"]
        if not (m >= p.first_minute and m <= p.last_minute and mtc >= 60 and adr_px > 0) or not (gap > 0 or gap < 0):
            return None
        go = p.mode == "go"
        # go: trade with the gap; fill: trade against it
        side = ("long" if gap > 0 else "short") if go else ("short" if gap > 0 else "long")
        long = side == "long"
        close, vwap = float(row["close"]), float(row["vwap"])

        c = CheckList()
        c.add("time_window", True, int(m), f"{p.first_minute}-{p.last_minute} min after open, >= 60 min to close")
        c.add("gap_size", abs(gap) >= p.min_gap_pct, float(gap), f"|gap| >= {p.min_gap_pct}%",
              f"Open {row['dc_day_open']:.2f} vs prior close {row['dc_prev_close']:.2f}")
        ga = row[f"{k}_gap_adr"]
        c.add("gap_vs_adr", abs(ga) >= p.min_gap_adr, float(ga), f"|gap| >= {p.min_gap_adr} ADR ({row['dc_adr_pct']:.2f}%)")
        rv = row["rel_volume"]
        c.add("in_play_rel_volume", rv >= p.min_rel_volume, float(rv), f">= {p.min_rel_volume}x")
        cross = row[f"{k}_cross_up"] if long else row[f"{k}_cross_dn"]
        lvl = row["or_high"] if long else row["or_low"]
        c.add("opening_range_break", bool(cross), close,
              f"first close {'above OR high' if long else 'below OR low'} {lvl:.2f}",
              "with the gap" if go else "against the gap (failed gap)")
        c.add("vwap_side", (close > vwap) if long else (close < vwap), vwap, f"close {'above' if long else 'below'} VWAP")
        filled = row[f"{k}_filled"]
        if go:
            c.add("gap_unfilled", filled < 1, float(filled), "< 1 (gap never filled today)")
        else:
            c.add("gap_mostly_open", filled <= p.max_fill_frac, float(filled), f"<= {p.max_fill_frac} of the gap filled so far")
        risk = float(row[f"{k}_risk_{side}"])
        target = float(row[f"{k}_target_{side}"])
        rr = float(row[f"{k}_rr_{side}"])
        if not go:
            c.add("reward_risk", rr >= p.min_rr, rr, f">= {p.min_rr}", "Target = prior close (gap fill)")
        if not c.all_passed:
            return None
        stop = close - risk if long else close + risk
        feats = base_features(row) | {
            "risk_pct": risk / close * 100,
            "side": 1.0 if long else -1.0,
            "adr_pct": float(row["dc_adr_pct"]),
            "gap_pct": float(gap),
        }
        return Setup(symbol, self.name, side, df.index[i], close, stop, target, c.items, feats)
