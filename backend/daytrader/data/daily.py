"""Historical daily bars from Alpaca (SIP, split-adjusted), cached per symbol as parquet.

Used by the longer-horizon research (R6). One file per symbol under
`<cache_dir>/sip_split_daily/<SYMBOL>.parquet`; a request outside the cached range re-fetches
the union of both ranges. Sessions from today on are never cached (they may be incomplete).
The index is the session date as a tz-aware midnight timestamp in New York time.
"""

from __future__ import annotations

from datetime import date, datetime, time
from pathlib import Path

import numpy as np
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


# ---------------------------------------------------------------------------------------------
# R11 (linked stocks): daily bars 2016-01-04 .. 2026-09-30 with Alpaca adjustment "all" and
# "split", so the dividend factor close_all / close_split can be formed. Own folders; the hard
# end date keeps the locked holdout (2026-10-01 on) out of every request and every file.
#
# A ticker can pass to another company (DOW, DD, SNDK, Q, and IR, AA, FTI inside one membership
# interval). The minute bars behind the R10 snapshot were requested with one `asof` per calendar
# year (2016..2023) and one for 2024 on (research/r8_data.py). `r11_pieces` uses the same dates, so
# the factor always describes the company whose prices the snapshot holds. Column `seg` numbers the
# stretches with one continuous price history; no return or ratio may cross two of them.
# ---------------------------------------------------------------------------------------------
R11_START = date(2016, 1, 4)
R11_END = date(2026, 9, 30)
R11_DIRS = {"all": "sip_all_daily_r11", "split": "sip_splitonly_daily_r11"}


def _check_r11_end(last: date) -> None:
    if last > R11_END:
        raise ValueError(f"R11 daily bars end {R11_END}; {last} belongs to the locked holdout")


def r11_path(symbol: str, adjustment: str) -> Path:
    from ..config import get_settings

    return get_settings().cache_dir / R11_DIRS[adjustment] / f"{symbol}.parquet"


def _r11_frame(raw: list[dict]) -> pd.DataFrame:
    """Alpaca raw daily bars -> OHLCV indexed by NY midnight; raises if any bar is in the holdout.
    Zero-volume bars are dropped: Alpaca pads a delisted ticker with flat bars at its last price."""
    if not raw:
        return _empty()
    df = pd.DataFrame(raw)
    out = pd.DataFrame({"open": df["o"], "high": df["h"], "low": df["l"], "close": df["c"], "volume": df["v"]})
    out = out.astype(float)
    out.index = pd.DatetimeIndex(pd.to_datetime(df["t"], utc=True)).tz_convert(NY).normalize()
    out = out[~out.index.duplicated(keep="last")].sort_index()
    _check_r11_end(out.index[-1].date())
    return out[out["volume"] > 0]


def _r11_request(dl, symbols: list[str], adjustment: str, asof: date | None, start: date = R11_START,
                 end: date = R11_END) -> dict[str, pd.DataFrame]:
    """One (paginated) multi-symbol request through `dl`'s rate-limited client."""
    import time as _t

    from alpaca.data.enums import Adjustment, DataFeed
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame

    _check_r11_end(end)
    kw = dict(symbol_or_symbols=symbols, timeframe=TimeFrame.Day, feed=DataFeed.SIP, adjustment=Adjustment(adjustment),
              start=pd.Timestamp(start, tz=NY).to_pydatetime(),
              end=pd.Timestamp(datetime.combine(end, time(23, 59)), tz=NY).to_pydatetime())
    if asof is not None:
        kw["asof"] = asof.isoformat()
    for attempt in range(6):
        try:
            raw = dl.client.get_stock_bars(StockBarsRequest(**kw)) or {}
            break
        except Exception as exc:  # network errors: back off and retry
            if attempt == 5:
                raise
            dl.log(f"  retry after {exc!r}")
            _t.sleep(15 * (attempt + 1))
    return {s: _r11_frame(raw.get(s) or []) for s in symbols}


def r11_pieces(symbol: str) -> list[tuple[date | None, date, date]]:
    """(asof, first day, last day) requests that cover R11_START..R11_END, oldest first."""
    from ..research.universe_sp500 import asof_for

    if symbol == "SPY":
        return [(None, R11_START, R11_END)]
    windows = [(date(y, 1, 1), date(y, 12, 31)) for y in range(2016, 2024)] + [(date(2024, 1, 2), R11_END)]
    out: list[tuple[date | None, date, date]] = []
    for lo, hi in windows:
        asof = asof_for(symbol, lo, hi)
        if out and out[-1][0] == asof:
            out[-1] = (asof, out[-1][1], hi)
        else:
            out.append((asof, max(lo, R11_START), hi))
    return out


def _stitch(parts: list[tuple[date, pd.DataFrame]]) -> pd.DataFrame:
    """parts = [(first day to use, bars, which start OVERLAP earlier)], oldest first -> one frame +
    `seg`. A piece continues the previous one when both show the same closes in the overlap."""
    out = parts[0][1].assign(seg=0)
    for first, new in parts[1:]:
        t = pd.Timestamp(first, tz=NY)
        use = new[new.index >= t]
        if use.empty:
            continue
        seg = 0
        if len(out):
            common = out.index.intersection(new.index[new.index < t])
            same = len(common) > 0 and np.allclose(out.loc[common, "close"], new.loc[common, "close"], rtol=1e-4, atol=0)
            seg = int(out["seg"].iloc[-1]) + (0 if same else 1)
        out = pd.concat([out, use.assign(seg=seg)])
    return out


R11_OVERLAP_DAYS = 20


def download_r11(symbols: list[str] | None = None, per_minute: float = 150, chunk: int = 25, batch: int = 100,
                 log=print, dl=None) -> int:
    """Fill the R11 daily cache (resumable: existing files are skipped). Returns files written."""
    import os
    from collections import defaultdict

    from ..research.universe_sp500 import tickers_between
    from .historical import ArchiveDownloader

    symbols = ["SPY", *tickers_between(R11_START, R11_END)] if symbols is None else symbols
    dl = dl or ArchiveDownloader(per_minute=per_minute, log=log)
    written = 0
    for adj in R11_DIRS:
        todo = [s for s in symbols if not r11_path(s, adj).exists()]
        for b in range(0, len(todo), batch):
            part = todo[b:b + batch]
            groups: dict[tuple, list[str]] = defaultdict(list)
            for s in part:
                for piece in r11_pieces(s):
                    groups[piece].append(s)
            got: dict[str, list[tuple[date, pd.DataFrame]]] = defaultdict(list)
            for (asof, lo, hi), syms in sorted(groups.items(), key=lambda kv: kv[0][1]):  # oldest piece first
                start = max(R11_START, date.fromordinal(lo.toordinal() - R11_OVERLAP_DAYS))
                for k in range(0, len(syms), chunk):
                    for s, df in _r11_request(dl, syms[k:k + chunk], adj, asof, start, hi).items():
                        got[s].append((lo, df))
            for s in part:
                df = _stitch(got[s])
                if len(df):
                    _check_r11_end(df.index[-1].date())
                p = r11_path(s, adj)
                p.parent.mkdir(parents=True, exist_ok=True)
                tmp = p.with_suffix(".tmp")
                df.to_parquet(tmp)
                os.replace(tmp, p)
                written += 1
            log(f"[r11 daily] {adj}: {b + len(part)}/{len(todo)} symbols, {dl.requests} requests")
    return written


def load_daily_r11(symbol: str, adjustment: str, start: date = R11_START, end: date = R11_END) -> pd.DataFrame:
    """Cached daily OHLCV + `seg` for sessions in [start, end]. Never downloads."""
    _check_r11_end(end)
    df = pd.read_parquet(r11_path(symbol, adjustment))
    if len(df):
        _check_r11_end(df.index[-1].date())
    return df[(df.index >= pd.Timestamp(start, tz=NY)) & (df.index <= pd.Timestamp(end, tz=NY))].copy()


def factor_from_closes(close_all: np.ndarray, close_split: np.ndarray, seg: np.ndarray | None = None,
                       tol: float | None = None) -> np.ndarray:
    """Cumulated dividend factor (D, N) from (D, N) closes, as pre-registered in exp_r11: the daily
    ratio of close_all / close_split, set to 1 within `tol` of 1 and wherever a bar is missing on
    either day (or `seg` changes), cumulated from 1 on the first day."""
    if tol is None:
        from ..research.exp_r11 import DIV_TOL as tol
    with np.errstate(invalid="ignore", divide="ignore"):
        f = close_all / close_split
        ratio = f[1:] / f[:-1]
    ratio[~np.isfinite(ratio) | (np.abs(ratio - 1) <= tol)] = 1.0
    if seg is not None:
        ratio[seg[1:] != seg[:-1]] = 1.0
    return np.vstack([np.ones((1, f.shape[1])), np.cumprod(ratio, axis=0)])


def dividend_factor(symbols: list[str], days) -> np.ndarray:
    """(D, N) factor for consecutive sessions `days`; multiply split-adjusted prices by it to get
    total-return prices. A symbol that was never downloaded raises FileNotFoundError."""
    days = [pd.Timestamp(d).date() for d in days]
    _check_r11_end(max(days))
    idx = pd.DatetimeIndex([pd.Timestamp(d, tz=NY) for d in days])
    a, s, g = (np.full((len(days), len(symbols)), np.nan) for _ in range(3))
    for j, sym in enumerate(symbols):
        fa, fs = load_daily_r11(sym, "all"), load_daily_r11(sym, "split")
        a[:, j] = fa["close"].reindex(idx).to_numpy(dtype=float)
        s[:, j] = fs["close"].reindex(idx).to_numpy(dtype=float)
        g[:, j] = fs["seg"].reindex(idx).to_numpy(dtype=float)
    return factor_from_closes(a, s, g)
