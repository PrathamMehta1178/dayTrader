"""Build the training set: run every strategy over history, label each setup with the
triple barrier, and attach its features.

One row per setup: identifiers, the FEATURES columns, and label columns
(outcome, r_multiple, hit_target, ...). Saved as parquet under backend/datasets/.
"""

from __future__ import annotations

import json
import zlib
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import BACKEND, get_settings
from ..costs import DEFAULT_COST, CostModel
from ..data.calendar import session_closes
from ..data.historical import NY, get_bars
from ..indicators import prepare
from ..strategies import Strategy, default_strategies
from .features import FEATURES, add_context_columns, market_frame, setup_features
from .labeling import Label, label_setup

DATASET_DIR = BACKEND / "datasets"
MARKET_SYMBOL = "SPY"
WARMUP_DAYS = 35


def _prepared(symbol: str, start: date, end: date, closes) -> pd.DataFrame:
    bars = get_bars(symbol, start - timedelta(days=WARMUP_DAYS), end)
    if bars.empty:
        return bars
    return add_context_columns(prepare(bars, closes=closes))


def build_rows(
    symbol: str,
    df: pd.DataFrame,
    start: date,
    market: pd.DataFrame | None,
    strategies: list[Strategy],
    cost: CostModel = DEFAULT_COST,
    baseline_draws: int = 0,
    seed: int = 0,
    exit_policy=None,
) -> list[dict]:
    """One row per setup with gross labels (ideal fill at the signal close), net labels
    (next-bar-open fill + costs via backtest.simulate_fill) and, optionally, the clean
    random-entry baseline. R is always measured in the setup's planned risk per share.

    `exit_policy` (an `exits.ExitPolicy`, default None = fixed stop/target) is applied to the
    gross label, the net fill and the baseline alike."""
    from ..backtest import simulate_fill
    from ..research.baseline import random_baseline

    rng = np.random.default_rng(seed)
    rows = []
    t0 = pd.Timestamp(start, tz=NY)
    for strat in strategies:
        for s in strat.scan(df, symbol, start=t0):
            if exit_policy is None:
                lab = label_setup(s, df)
            else:
                res = exit_policy.run(s, df)
                lab = None if res is None else Label(
                    res.outcome, res.avg_price(), df.index[res.last.j], res.last.j - res.entry_index, res.r_multiple(s)
                )
            if lab is None:
                continue
            bps = cost.slippage_bps(s.features.get("atr_pct"))
            fill = simulate_fill(s, df, slippage_bps=bps, exit_policy=exit_policy)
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
                "target": s.target,
                **{f"x_{k}": v for k, v in setup_features(s, df, market).items()},
                "outcome": lab.outcome,
                "r_multiple": lab.r_multiple,  # gross
                "bars_held": lab.bars_held,
                "hit_target": lab.hit_target,
                "slippage_bps": bps,
                "net_r": net_r,
                "net_outcome": net_outcome,
                "cost_r": lab.r_multiple - net_r if skip is None else np.nan,
                "skip_reason": skip,
            }
            if baseline_draws:
                row["baseline_net_r"] = random_baseline(s, df, cost, rng, draws=baseline_draws, exit_policy=exit_policy)
            rows.append(row)
    return rows


def _symbol_rows(args) -> list[dict]:
    sym, start, end, closes, market, strategies, cost, baseline_draws, exit_policy = args
    df = _prepared(sym, start, end, closes)
    if df.empty:
        return []
    return build_rows(
        sym, df, start, market, strategies, cost, baseline_draws, seed=zlib.crc32(sym.encode()), exit_policy=exit_policy
    )


def build_dataset(
    start: date,
    end: date,
    symbols: list[str] | None = None,
    strategies: list[Strategy] | None = None,
    progress=None,
    cost: CostModel = DEFAULT_COST,
    baseline_draws: int = 0,
    workers: int = 1,
    exit_policy=None,
) -> pd.DataFrame:
    """Labeled setups for every symbol. workers > 1 uses a process pool (one symbol per task);
    results are identical to the sequential path (per-symbol RNG seeds)."""
    symbols = symbols or get_settings().symbols
    strategies = strategies or default_strategies()
    closes = session_closes(start - timedelta(days=WARMUP_DAYS), end)
    spy = _prepared(MARKET_SYMBOL, start, end, closes)
    market = market_frame(spy) if not spy.empty else None
    tasks = [(sym, start, end, closes, market, strategies, cost, baseline_draws, exit_policy) for sym in symbols]

    rows: list[dict] = []
    if workers <= 1:
        for t in tasks:
            if progress:
                progress(t[0])
            rows.extend(_symbol_rows(t))
    else:
        from concurrent.futures import ProcessPoolExecutor, as_completed

        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_symbol_rows, t): t[0] for t in tasks}
            for f in as_completed(futs):
                if progress:
                    progress(futs[f])
                rows.extend(f.result())
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(["timestamp", "symbol", "strategy"]).reset_index(drop=True)
    return out


def feature_matrix(ds: pd.DataFrame) -> pd.DataFrame:
    return ds[[f"x_{k}" for k in FEATURES]].rename(columns=lambda c: c[2:]).astype(float)


def save_dataset(ds: pd.DataFrame, name: str, meta: dict) -> Path:
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    path = DATASET_DIR / f"{name}.parquet"
    ds.to_parquet(path)
    (DATASET_DIR / f"{name}.json").write_text(json.dumps(meta, indent=2, default=str))
    return path


def load_dataset(name: str) -> pd.DataFrame:
    return pd.read_parquet(DATASET_DIR / f"{name}.parquet")
