"""Re-size a strategy's stop (and target) on a longer horizon than the 1-minute ATR.

`WiderStops(inner, StopParams(...))` scans with the inner strategy, then sets

    risk = max(original risk,
               atr_mult x ATR of `atr_minutes` bars      (if atr_minutes),
               adr_frac x average daily range, prior 14 sessions  (if adr_frac),
               the cost floor: risk such that a round trip costs <= max_cost_r R  (if max_cost_r))

The cost floor uses the same cost model as the labels: a stopped trade pays slippage on entry and
exit, so cost_R = 2 * slip_bps/1e4 * entry / risk.

Target: "keep" keeps the inner target price (VWAP reversion's target is VWAP) and drops setups whose
new reward:risk is below `min_rr`; "scale" keeps the inner reward:risk multiple (ORB); "rr" sets a
fixed multiple `rr`. Setups never get a tighter stop than the inner strategy chose.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
import pandas as pd

from ..costs import DEFAULT_COST, CostModel
from ..data.resample import higher_tf_atr, prior_daily_range
from .base import Setup, Strategy


@dataclass(frozen=True)
class StopParams:
    atr_minutes: int | None = None
    atr_mult: float = 1.5
    adr_frac: float | None = None
    adr_days: int = 14
    max_cost_r: float | None = None
    cost: CostModel = DEFAULT_COST
    target: Literal["keep", "scale", "rr"] = "keep"
    rr: float = 2.0
    min_rr: float = 0.0


def resize(setup: Setup, min_risk: float, p: StopParams) -> Setup | None:
    """Widen `setup`'s stop to at least `min_risk` per share and re-place the target."""
    risk0 = setup.risk_per_share
    risk = max(risk0, min_risk) if np.isfinite(min_risk) else risk0
    sign = 1.0 if setup.side == "long" else -1.0
    stop = setup.entry - sign * risk
    if p.target == "keep":
        target = setup.target
    elif p.target == "scale":
        target = setup.entry + sign * setup.reward_risk * risk
    else:
        target = setup.entry + sign * p.rr * risk
    rr = abs(target - setup.entry) / risk
    if rr < p.min_rr or rr <= 0:
        return None
    feats = setup.features | {"risk_pct": risk / setup.entry * 100, "orig_risk_pct": risk0 / setup.entry * 100}
    return replace(setup, stop=float(stop), target=float(target), features=feats)


class WiderStops(Strategy):
    def __init__(self, inner: Strategy, params: StopParams) -> None:
        self.inner = inner
        self.p = params
        self.name = inner.name

    def evaluate(self, df: pd.DataFrame, i: int, symbol: str) -> Setup | None:  # pragma: no cover
        raise NotImplementedError("WiderStops works through scan()")

    def scan(
        self, df: pd.DataFrame, symbol: str, start: pd.Timestamp | None = None, use_prefilter: bool = True
    ) -> list[Setup]:
        setups = self.inner.scan(df, symbol, start=start, use_prefilter=use_prefilter)
        if not setups:
            return []
        p = self.p
        atr = higher_tf_atr(df, p.atr_minutes) if p.atr_minutes else None
        adr = prior_daily_range(df, p.adr_days) if p.adr_frac else None
        out = []
        for s in setups:
            floors = [0.0]
            if atr is not None:
                floors.append(p.atr_mult * float(atr.get(s.timestamp, np.nan)))
            if adr is not None:
                floors.append(p.adr_frac * float(adr.get(s.timestamp, np.nan)))
            if p.max_cost_r:
                slip = p.cost.slippage_bps(s.features.get("atr_pct")) / 1e4
                floors.append(2 * slip * s.entry / p.max_cost_r)
            floors = [f for f in floors if np.isfinite(f)]
            r = resize(s, max(floors), p)
            if r is not None:
                out.append(r)
        return out
