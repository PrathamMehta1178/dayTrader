"""ORB hold-to-close (R6 bridge from intraday to longer holds).

Same ORB entries as the default strategy, but no 2R target: the trade is held until the stop or
the time exit at 5 minutes before the close (3:55pm on a normal day). Fills, costs and the clean
random baseline are the standard intraday ones (backtest.simulate_fill, costs.DEFAULT_COST,
research.baseline.random_baseline), only with the bar limit lifted so nothing exits early.
"""

from __future__ import annotations

import zlib
from datetime import date, timedelta

import numpy as np
import pandas as pd

from ..backtest import simulate_fill
from ..costs import CostModel
from ..data.calendar import session_closes
from ..ml.dataset import WARMUP_DAYS, _prepared
from ..ml.labeling import label_setup
from ..strategies.orb import OpeningRangeBreakout, ORBParams
from .baseline import random_baseline

NY = "America/New_York"
FULL_DAY_BARS = 400  # more than a session: only the stop or the close-time exit can end a trade
NO_TARGET_RR = 1000.0  # a target this far away is never reached intraday


class ORBHoldToClose(OpeningRangeBreakout):
    name = "orb_close"

    def __init__(self, params: ORBParams | None = None) -> None:
        super().__init__(params or ORBParams(rr=NO_TARGET_RR))


def hold_rows(symbol: str, df: pd.DataFrame, start: date, cost: CostModel, baseline_draws: int, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    rows = []
    for s in ORBHoldToClose().scan(df, symbol, start=pd.Timestamp(start, tz=NY)):
        lab = label_setup(s, df, max_bars=FULL_DAY_BARS)
        if lab is None:
            continue
        bps = cost.slippage_bps(s.features.get("atr_pct"))
        fill = simulate_fill(s, df, slippage_bps=bps, max_bars=FULL_DAY_BARS)
        if isinstance(fill, str):
            net_r, net_outcome, skip = np.nan, None, fill
        else:
            net_r, net_outcome, skip = fill.pnl_per_share / s.risk_per_share, fill.outcome, None
        row = {
            "symbol": symbol,
            "strategy": s.strategy,
            "side": s.side,
            "timestamp": s.timestamp,
            "entry": s.entry,
            "stop": s.stop,
            "risk_pct": s.risk_per_share / s.entry * 100,
            "outcome": lab.outcome,
            "r_multiple": lab.r_multiple,
            "bars_held": lab.bars_held,
            "slippage_bps": bps,
            "net_r": net_r,
            "net_outcome": net_outcome,
            "cost_r": lab.r_multiple - net_r if skip is None else np.nan,
            "skip_reason": skip,
        }
        if baseline_draws:
            row["baseline_net_r"] = random_baseline(s, df, cost, rng, draws=baseline_draws, max_bars=FULL_DAY_BARS)
        rows.append(row)
    return rows


def _symbol(args) -> list[dict]:
    sym, start, end, closes, cost, draws = args
    df = _prepared(sym, start, end, closes)
    if df.empty:
        return []
    df = df[df.index.date <= end]
    return hold_rows(sym, df, start, cost, draws, seed=zlib.crc32(sym.encode()))


def build(e, workers: int = 1, progress=None) -> pd.DataFrame:
    """Experiment.builder for ORB hold-to-close."""
    from .universe import load_universe

    syms = e.symbols or load_universe()
    closes = session_closes(e.start - timedelta(days=WARMUP_DAYS), e.end)
    tasks = [(s, e.start, e.end, closes, e.cost, e.baseline_draws) for s in syms]
    rows: list[dict] = []
    if workers <= 1:
        for t in tasks:
            if progress:
                progress(t[0])
            rows.extend(_symbol(t))
    else:
        from concurrent.futures import ProcessPoolExecutor, as_completed

        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_symbol, t): t[0] for t in tasks}
            for f in as_completed(futs):
                if progress:
                    progress(futs[f])
                rows.extend(f.result())
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(["timestamp", "symbol", "strategy"]).reset_index(drop=True)
    return out
