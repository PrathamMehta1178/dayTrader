"""Historical daily bars from Alpaca (SIP, split-adjusted), cached per symbol as parquet.

Used by the longer-horizon research (R6). One file per symbol under
`<cache_dir>/sip_split_daily/<SYMBOL>.parquet`; a request outside the cached range re-fetches
the union of both ranges. Sessions from today on are never cached (they may be incomplete).
The index is the session date as a tz-aware midnight timestamp in New York time.
"""

from __future__ import annotations

from datetime import date, datetime, time
from pathlib import Path

import pandas as pd

from .historical import COLS, NY, _client

ADJUSTMENT = "split"


def _cache_path(symbol: str) -> Path:
    from ..config import get_settings

    return get_settings().cache_dir / f"sip_{ADJUSTMENT}_daily" / f"{symbol}.parquet"


def _empty() -> pd.DataFrame:
    return pd.DataFrame(columns=COLS, index=pd.DatetimeIndex([], tz=NY), dtype=float)


def _fetch(symbol: str, start: date, end: date) -> pd.DataFrame:
    from alpaca.data.enums import Adjustment, DataFeed
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame

    start_dt = pd.Timestamp(datetime.combine(start, time(0, 0)), tz=NY)
    end_dt = pd.Timestamp(datetime.combine(end, time(23, 59)), tz=NY)
    end_dt = min(end_dt, pd.Timestamp.now(tz=NY) - pd.Timedelta(minutes=16))  # free plan: SIP >15 min old
    req = StockBarsRequest(
        symbol_or_symbols=symbol,
        timeframe=TimeFrame.Day,
        start=start_dt.to_pydatetime(),
        end=end_dt.to_pydatetime(),
        feed=DataFeed.SIP,
        adjustment=Adjustment(ADJUSTMENT),
    )
    bars = _client().get_stock_bars(req).df  # _client() enforces paper keys
    if bars.empty:
        return _empty()
    if isinstance(bars.index, pd.MultiIndex):
        bars = bars.xs(symbol, level="symbol")
    idx = bars.index.tz_convert(NY).normalize()
    out = bars[COLS].astype(float)
    out.index = idx
    return out[~out.index.duplicated(keep="last")].sort_index()


def get_daily_bars(symbol: str, start: date, end: date, use_cache: bool = True) -> pd.DataFrame:
    """Daily OHLCV for sessions in [start, end] inclusive."""
    path = _cache_path(symbol)
    today = pd.Timestamp.now(tz=NY).normalize()
    cached = pd.read_parquet(path) if use_cache and path.exists() else None
    lo, hi = pd.Timestamp(start, tz=NY), pd.Timestamp(end, tz=NY)
    covered = False
    if cached is not None and cached.attrs.get("start") and cached.attrs.get("end"):
        covered = pd.Timestamp(cached.attrs["start"], tz=NY) <= lo and hi <= pd.Timestamp(cached.attrs["end"], tz=NY)
    if covered:
        df = cached
    else:
        f_lo, f_hi = lo, hi
        if cached is not None and cached.attrs.get("start"):
            f_lo = min(lo, pd.Timestamp(cached.attrs["start"], tz=NY))
            f_hi = max(hi, pd.Timestamp(cached.attrs["end"], tz=NY))
        df = _fetch(symbol, f_lo.date(), f_hi.date())
        df = df[df.index < today]  # never cache a session that may be in progress
        cache_end = min(f_hi, today - pd.Timedelta(days=1))
        df.attrs = {"start": f_lo.date().isoformat(), "end": cache_end.date().isoformat()}
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(path)
    return df[(df.index >= lo) & (df.index <= hi)].copy()


# ---------------------------------------------------------------------------------------------
# Pre-dev archive (R6b): daily bars from the start of Alpaca's history (2016) up to the last
# session before the research dev period. Cached in its own folder so it never rewrites the
# shared dev cache and never contains a row after ARCHIVE_END.
# ---------------------------------------------------------------------------------------------
ARCHIVE_START = date(2016, 1, 1)
ARCHIVE_END = date(2023, 12, 29)


def _archive_path(symbol: str) -> Path:
    from ..config import get_settings

    return get_settings().cache_dir / f"sip_{ADJUSTMENT}_daily_archive" / f"{symbol}.parquet"


def get_daily_bars_archive(symbol: str, start: date, end: date, use_cache: bool = True) -> pd.DataFrame:
    """Daily OHLCV for sessions in [start, end] within [ARCHIVE_START, ARCHIVE_END]."""
    if end > ARCHIVE_END:
        raise ValueError(f"The archive ends {ARCHIVE_END}; later data belongs to the dev period or the holdout")
    path = _archive_path(symbol)
    if use_cache and path.exists():
        df = pd.read_parquet(path)
    else:
        df = _fetch(symbol, ARCHIVE_START, ARCHIVE_END)
        df = df[df.index <= pd.Timestamp(ARCHIVE_END, tz=NY)]
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(path)
    lo, hi = pd.Timestamp(max(start, ARCHIVE_START), tz=NY), pd.Timestamp(end, tz=NY)
    return df[(df.index >= lo) & (df.index <= hi)].copy()
