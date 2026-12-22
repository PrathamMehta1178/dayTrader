"""Add the R4 regime features to an existing dataset without re-running strategies or labels.

Datasets built before the regime features existed have no `x_<regime>` columns. `augment`
reloads each symbol's cached bars, recomputes the same causal columns as
`features.add_context_columns`, and reads them at each setup's timestamp, so an augmented
dataset matches what `build_rows` would produce today.
"""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd

from ..data.calendar import session_closes
from ..data.historical import NY, get_bars
from ..indicators import add_session_columns, add_vwap
from .features import REGIME_COLS, add_regime_columns

WARMUP_DAYS = 35
MARKET_SYMBOL = "SPY"
MARKET_KEY = "__market__"  # SPY can also be a traded symbol; keep its two uses apart


def regime_frame(bars: pd.DataFrame, closes: dict) -> pd.DataFrame:
    df = bars.copy()
    add_session_columns(df, closes)
    add_vwap(df)
    add_regime_columns(df)
    return df


def _symbol_values(args) -> pd.DataFrame:
    key, timestamps, start, end, closes = args
    sym = MARKET_SYMBOL if key == MARKET_KEY else key
    bars = get_bars(sym, start - timedelta(days=WARMUP_DAYS), end)
    if bars.empty:
        return pd.DataFrame(index=timestamps)
    df = regime_frame(bars, closes)
    cols = REGIME_COLS + ["trend_ret_adr", "realized_vol"]
    return df[cols].reindex(pd.DatetimeIndex(timestamps))


def augment(ds: pd.DataFrame, workers: int = 4, progress=None) -> pd.DataFrame:
    """Return a copy of `ds` with x_<regime feature> columns filled in."""
    ds = ds.copy()
    ts = pd.to_datetime(ds["timestamp"]).dt.tz_convert(NY)
    start, end = ts.min().date(), ts.max().date()
    closes = session_closes(start - timedelta(days=WARMUP_DAYS), end)
    tasks = [(sym, ts[g.index].tolist(), start, end, closes) for sym, g in ds.groupby("symbol")]
    tasks.append((MARKET_KEY, sorted(set(ts)), start, end, closes))

    results: dict[str, pd.DataFrame] = {}
    if workers <= 1:
        for t in tasks:
            results[t[0]] = _symbol_values(t)
            if progress:
                progress(t[0])
    else:
        from concurrent.futures import ProcessPoolExecutor, as_completed

        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_symbol_values, t): t[0] for t in tasks}
            for f in as_completed(futs):
                results[futs[f]] = f.result()
                if progress:
                    progress(futs[f])

    mkt = results.pop(MARKET_KEY)
    side = np.where(ds["side"] == "long", 1.0, -1.0)
    for c in REGIME_COLS + ["trend_ret_adr"]:
        ds[f"_{c}"] = np.nan
    for sym, g in ds.groupby("symbol"):
        vals = results.get(sym)
        if vals is None or vals.empty:
            continue
        sub = vals.reindex(pd.DatetimeIndex(ts[g.index]))
        for c in REGIME_COLS + ["trend_ret_adr"]:
            if c in sub:
                ds.loc[g.index, f"_{c}"] = sub[c].to_numpy()
    for c in REGIME_COLS:
        ds[f"x_{c}"] = ds.pop(f"_{c}")
    ds["x_trend_alignment"] = side * ds.pop("_trend_ret_adr")
    m = mkt.reindex(pd.DatetimeIndex(ts))
    ds["x_mkt_realized_vol"] = m["realized_vol"].to_numpy()
    ds["x_mkt_range_exhaustion"] = m["range_exhaustion"].to_numpy()
    return ds
