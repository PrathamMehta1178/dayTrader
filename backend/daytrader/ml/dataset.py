"""Build the training set: run every strategy over history, label each setup with the
triple barrier, and attach its features.

One row per setup: identifiers, the FEATURES columns, and label columns
(outcome, r_multiple, hit_target, ...). Saved as parquet under backend/datasets/.
"""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from ..config import BACKEND, get_settings
from ..data.calendar import session_closes
from ..data.historical import NY, get_bars
from ..indicators import prepare
from ..strategies import Strategy, default_strategies
from .features import FEATURES, add_context_columns, market_frame, setup_features
from .labeling import label_setup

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
) -> list[dict]:
    rows = []
    t0 = pd.Timestamp(start, tz=NY)
    for strat in strategies:
        for s in strat.scan(df, symbol, start=t0):
            lab = label_setup(s, df)
            if lab is None:
                continue
            rows.append(
                {
                    "symbol": symbol,
                    "strategy": s.strategy,
                    "side": s.side,
                    "timestamp": s.timestamp,
                    "entry": s.entry,
                    "stop": s.stop,
                    "target": s.target,
                    **{f"x_{k}": v for k, v in setup_features(s, df, market).items()},
                    "outcome": lab.outcome,
                    "r_multiple": lab.r_multiple,
                    "bars_held": lab.bars_held,
                    "hit_target": lab.hit_target,
                }
            )
    return rows


def build_dataset(
    start: date,
    end: date,
    symbols: list[str] | None = None,
    strategies: list[Strategy] | None = None,
    progress=None,
) -> pd.DataFrame:
    symbols = symbols or get_settings().symbols
    strategies = strategies or default_strategies()
    closes = session_closes(start - timedelta(days=WARMUP_DAYS), end)
    spy = _prepared(MARKET_SYMBOL, start, end, closes)
    market = market_frame(spy) if not spy.empty else None

    rows: list[dict] = []
    for sym in symbols:
        if progress:
            progress(sym)
        df = spy if sym == MARKET_SYMBOL else _prepared(sym, start, end, closes)
        if df.empty:
            continue
        rows.extend(build_rows(sym, df, start, market, strategies))
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values("timestamp").reset_index(drop=True)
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
