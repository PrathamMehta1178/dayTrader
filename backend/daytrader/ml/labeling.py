"""Triple-barrier labeling: for each setup, which came first, target, stop, or the time limit?

Walks forward bar by bar from the bar after the signal, same session only. Assumes the
entry filled at the setup's entry price (the backtester adds slippage separately).

Conservative conventions, so the model is never trained on optimistic outcomes:
- If one bar touches both stop and target, count it as the stop (we can't know the order).
- If a bar opens beyond the stop (a gap), exit at that open, i.e. worse than the stop.
- A gap beyond the target exits at the open (a resting limit fills there).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

import pandas as pd

from ..strategies.base import Setup

Outcome = Literal["target", "stop", "time"]


@dataclass
class Label:
    outcome: Outcome
    exit_price: float
    exit_time: pd.Timestamp
    bars_held: int
    r_multiple: float

    @property
    def hit_target(self) -> int:
        return int(self.outcome == "target")


def label_setup(setup: Setup, df: pd.DataFrame, max_bars: int = 120, exit_minutes_before_close: int = 5) -> Label | None:
    if setup.timestamp not in df.index or setup.risk_per_share <= 0:
        return None
    i = df.index.get_loc(setup.timestamp)
    day = setup.timestamp.date()
    long = setup.side == "long"
    sign = 1.0 if long else -1.0
    entry, stop, target = setup.entry, setup.stop, setup.target

    def result(outcome: Outcome, price: float, j: int) -> Label:
        r = (price - entry) * sign / setup.risk_per_share
        return Label(outcome, float(price), df.index[j], j - i, float(r))

    last = None
    for j in range(i + 1, min(len(df), i + 1 + max_bars)):
        if df.index[j].date() != day:
            break
        bar = df.iloc[j]
        if "minutes_to_close" in df.columns and bar["minutes_to_close"] <= exit_minutes_before_close:
            break
        last = j
        o, h, lo = bar["open"], bar["high"], bar["low"]
        if long:
            if o <= stop:
                return result("stop", o, j)
            if o >= target:
                return result("target", o, j)
            if lo <= stop:
                return result("stop", stop, j)
            if h >= target:
                return result("target", target, j)
        else:
            if o >= stop:
                return result("stop", o, j)
            if o <= target:
                return result("target", o, j)
            if h >= stop:
                return result("stop", stop, j)
            if lo <= target:
                return result("target", target, j)

    if last is None:
        return None
    return result("time", float(df.iloc[last]["close"]), last)


def label_setups(setups: list[Setup], df: pd.DataFrame, **kw) -> pd.DataFrame:
    """One row per labelable setup: identifiers, features, and label columns."""
    rows = []
    for s in setups:
        lab = label_setup(s, df, **kw)
        if lab is None:
            continue
        rows.append(
            {
                "symbol": s.symbol,
                "strategy": s.strategy,
                "side": s.side,
                "timestamp": s.timestamp,
                "entry": s.entry,
                "stop": s.stop,
                "target": s.target,
                **{f"f_{k}": v for k, v in s.features.items()},
                **{k: v for k, v in asdict(lab).items()},
                "hit_target": lab.hit_target,
            }
        )
    return pd.DataFrame(rows)
