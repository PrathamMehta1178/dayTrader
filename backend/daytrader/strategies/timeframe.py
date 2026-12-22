"""Run any strategy on N-minute bars while trading (filling, exiting) on 1-minute bars.

`OnTimeframe(VWAPReversion(), minutes=5).scan(df_1min, ...)` resamples the 1-minute frame, runs
`prepare()` and the inner strategy on the N-minute bars, then maps each setup to the 1-minute bar at
whose close its bucket completed (so the next-bar-open entry is the following minute). The entry is
that bar's close (equal to the bucket close); stop and target levels are kept.

The setup's `atr_pct` feature is replaced by the 1-minute ATR% at the signal (the cost model is
calibrated on it); the N-minute value is kept as `atr_pct_tf`.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import time

import numpy as np
import pandas as pd

from ..data.resample import complete_at, resample_bars
from ..indicators import prepare
from .base import Setup, Strategy


def _closes(df: pd.DataFrame) -> dict:
    """date -> session close time, recovered from a prepared 1-minute frame."""
    if "minutes_to_close" not in df.columns:
        return {}
    first = df.groupby(df.index.date).head(1)
    out = {}
    for ts, mtc in zip(first.index, first["minutes_to_close"]):
        m = ts.hour * 60 + ts.minute + int(mtc)
        out[ts.date()] = time(m // 60, m % 60)
    return out


class OnTimeframe(Strategy):
    def __init__(self, inner: Strategy, minutes: int = 5) -> None:
        self.inner = inner
        self.minutes = minutes
        self.name = inner.name  # same strategy family; the experiment name says the timeframe

    def evaluate(self, df: pd.DataFrame, i: int, symbol: str) -> Setup | None:  # pragma: no cover
        raise NotImplementedError("OnTimeframe works through scan() on 1-minute bars")

    def scan(
        self, df: pd.DataFrame, symbol: str, start: pd.Timestamp | None = None, use_prefilter: bool = True
    ) -> list[Setup]:
        if df.empty:
            return []
        bars = prepare(resample_bars(df, self.minutes), closes=_closes(df))
        known = complete_at(df, self.minutes)
        atr1 = df["atr_pct"] if "atr_pct" in df.columns else None
        out = []
        for s in self.inner.scan(bars, symbol, start=start, use_prefilter=use_prefilter):
            ts = known.get(s.timestamp)
            if ts is None:
                continue
            feats = dict(s.features)
            if "atr_pct" in feats:
                feats["atr_pct_tf"] = feats["atr_pct"]
            if atr1 is not None and np.isfinite(atr1.at[ts]):
                feats["atr_pct"] = float(atr1.at[ts])
            out.append(replace(s, timestamp=ts, entry=float(df["close"].at[ts]), features=feats))
        return out

