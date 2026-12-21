"""Historical 1-minute bars from Alpaca, cached per symbol per day as parquet.

The free Alpaca plan serves SIP (all-exchange) historical bars as long as the request
ends more than 15 minutes ago, which is what we want for backtests and training.
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
from pathlib import Path

import pandas as pd

from ..broker import check_paper_keys
from ..config import get_settings

NY = "America/New_York"
COLS = ["open", "high", "low", "close", "volume"]


def _client():
    from alpaca.data.historical import StockHistoricalDataClient

    s = get_settings()
    check_paper_keys(s.alpaca_api_key)
    return StockHistoricalDataClient(s.alpaca_api_key, s.alpaca_secret_key)


def regular_hours(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    t = df.index.time
    return df[(t >= time(9, 30)) & (t < time(16, 0))]


ADJUSTMENT = "split"  # split-adjusted, so volume/price series stay continuous across splits


def _cache_path(symbol: str, d: date, feed: str = "sip") -> Path:
    return get_settings().cache_dir / f"{feed}_{ADJUSTMENT}" / symbol / f"{d.isoformat()}.parquet"


def _fetch(symbol: str, start: date, end: date, feed: str = "sip") -> pd.DataFrame:
    from alpaca.data.enums import Adjustment, DataFeed
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame

    start_dt = pd.Timestamp(datetime.combine(start, time(9, 30)), tz=NY)
    end_dt = pd.Timestamp(datetime.combine(end, time(16, 0)), tz=NY)
    if feed == "sip":  # free plan: SIP only when older than 15 minutes
        end_dt = min(end_dt, pd.Timestamp.now(tz=NY) - pd.Timedelta(minutes=16))
    req = StockBarsRequest(
        symbol_or_symbols=symbol,
        timeframe=TimeFrame.Minute,
        start=start_dt.to_pydatetime(),
        end=end_dt.to_pydatetime(),
        feed=DataFeed.SIP if feed == "sip" else DataFeed.IEX,
        adjustment=Adjustment(ADJUSTMENT),
    )
    bars = _client().get_stock_bars(req).df
    if bars.empty:
        return pd.DataFrame(columns=COLS, index=pd.DatetimeIndex([], tz=NY))
    if isinstance(bars.index, pd.MultiIndex):
        bars = bars.xs(symbol, level="symbol")
    bars.index = bars.index.tz_convert(NY)
    return regular_hours(bars[COLS].astype(float))


def trim_to_sessions(df: pd.DataFrame, closes: dict[date, time]) -> pd.DataFrame:
    """Drop bars at or after each day's actual close (early-close days) and on non-sessions."""
    if df.empty:
        return df
    d = df.index.date
    close_min = pd.Series(d).map(lambda x: closes[x].hour * 60 + closes[x].minute if x in closes else -1).to_numpy()
    bar_min = df.index.hour * 60 + df.index.minute
    return df[bar_min < close_min]


def get_bars(symbol: str, start: date, end: date, use_cache: bool = True, feed: str = "sip") -> pd.DataFrame:
    """1-minute regular-hours bars for [start, end] inclusive, trading sessions only.

    feed="sip": all exchanges (backtests/training). feed="iex": IEX only, matches the free
    real-time stream, so live relative-volume baselines are like-for-like."""
    from .calendar import session_closes

    today = pd.Timestamp.now(tz=NY).date()
    closes = session_closes(start, end)
    days = sorted(closes)
    if not days:
        return pd.DataFrame(columns=COLS, index=pd.DatetimeIndex([], tz=NY))
    missing = [d for d in days if not (use_cache and _cache_path(symbol, d, feed).exists())]

    if missing:
        fetched = _fetch(symbol, min(missing), max(missing), feed)
        by_day = {d: g for d, g in fetched.groupby(fetched.index.date)} if not fetched.empty else {}
        for d in missing:
            if d >= today:
                continue  # never cache a session that may still be in progress
            p = _cache_path(symbol, d, feed)
            p.parent.mkdir(parents=True, exist_ok=True)
            by_day.get(d, fetched.iloc[0:0]).to_parquet(p)
    else:
        by_day = {}

    frames = []
    for d in days:
        p = _cache_path(symbol, d, feed)
        if d in by_day:
            frames.append(by_day[d])
        elif p.exists():
            frames.append(pd.read_parquet(p))
    frames = [f for f in frames if not f.empty]
    if not frames:
        return pd.DataFrame(columns=COLS, index=pd.DatetimeIndex([], tz=NY))
    return trim_to_sessions(pd.concat(frames).sort_index(), closes)


def get_bars_with_history(symbol: str, day: date, history_days: int = 20, feed: str = "sip") -> pd.DataFrame:
    """Bars for `day` plus enough prior sessions to warm up relative-volume baselines."""
    start = day - timedelta(days=int(history_days * 1.5) + 5)
    return get_bars(symbol, start, day, feed=feed)
