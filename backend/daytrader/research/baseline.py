"""Clean random-entry baseline.

For each real setup, enter at random bars *at or after* the signal on the same day, with the same
side, the same stop distance (as % of price) and the same reward:risk, and run them through the same
fill + cost simulation. If a strategy's entries carry information, its net R should beat this.

Drawing only from times at or after the signal avoids the bias in the first diagnostic, where random
entries could land *before* a breakout and get a better price than the strategy could.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from ..backtest import simulate_fill
from ..costs import CostModel
from ..strategies.base import Setup


def random_baseline(
    setup: Setup,
    df: pd.DataFrame,
    cost: CostModel,
    rng: np.random.Generator,
    draws: int = 3,
    min_minutes_to_close: int = 30,
    exit_policy=None,
    max_bars: int = 120,
) -> float:
    """Mean net R of `draws` random same-day entries at/after the signal. NaN if none possible."""
    i = df.index.get_loc(setup.timestamp)
    day = setup.timestamp.date()
    dates = df.index.date
    j_end = i
    mtc = df["minutes_to_close"].to_numpy()
    while j_end + 1 < len(df) and dates[j_end + 1] == day and mtc[j_end + 1] >= min_minutes_to_close:
        j_end += 1
    candidates = np.arange(i, j_end + 1)
    if len(candidates) == 0:
        return float("nan")

    risk_frac = setup.risk_per_share / setup.entry
    sign = 1.0 if setup.side == "long" else -1.0
    closes = df["close"].to_numpy()
    atr_pct = df["atr_pct"].to_numpy() if "atr_pct" in df.columns else None
    out = []
    for j in rng.choice(candidates, size=draws, replace=True):
        e = float(closes[j])
        risk = risk_frac * e
        s = replace(
            setup,
            strategy="random",
            timestamp=df.index[j],
            entry=e,
            stop=e - sign * risk,
            target=e + sign * risk * setup.reward_risk,
            checks=[],
        )
        bps = cost.slippage_bps(None if atr_pct is None else float(atr_pct[j]))
        fill = simulate_fill(s, df, slippage_bps=bps, max_bars=max_bars, exit_policy=exit_policy)
        if isinstance(fill, str):
            continue
        out.append(fill.pnl_per_share / risk)
    return float(np.mean(out)) if out else float("nan")
