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


# ---------------------------------------------------------------------------------------------
# Pre-dev minute archive (R8, issue #72): split-adjusted SIP 1-minute bars, regular hours,
# 2016-01-04 .. 2023-12-29, ONE parquet per symbol-year under <cache_dir>/sip_split_archive/
# (per-day files would mean >1M files for the S&P 500). Its own folder, so it never touches the
# dev cache, and it refuses any date after ARCHIVE_END (dev period and holdout).
# ---------------------------------------------------------------------------------------------
ARCHIVE_START = date(2016, 1, 1)
ARCHIVE_END = date(2023, 12, 29)
ARCHIVE_DIR = "sip_split_archive"
# NYSE 13:00 early closes in the archive years. Sessions themselves come from SPY's daily
# archive bars (days SPY traded), so the archive needs no trading-API calendar call.
ARCHIVE_EARLY_CLOSES = {
    date(2016, 11, 25), date(2017, 7, 3), date(2017, 11, 24), date(2018, 7, 3), date(2018, 11, 23),
    date(2018, 12, 24), date(2019, 7, 3), date(2019, 11, 29), date(2019, 12, 24), date(2020, 11, 27),
    date(2020, 12, 24), date(2021, 11, 26), date(2022, 11, 25), date(2023, 7, 3), date(2023, 11, 24),
}


def _check_archive_range(end: date) -> None:
    if end > ARCHIVE_END:
        raise ValueError(f"The minute archive ends {ARCHIVE_END}; later data belongs to the dev period or the holdout")


def archive_path(symbol: str, year: int) -> Path:
    if year > ARCHIVE_END.year:
        raise ValueError(f"The minute archive ends {ARCHIVE_END}")
    return get_settings().cache_dir / ARCHIVE_DIR / symbol / f"{year}.parquet"


def archive_session_closes(start: date, end: date) -> dict[date, time]:
    """Trading sessions in [start, end] (within the archive) -> close time."""
    from .daily import get_daily_bars_archive

    _check_archive_range(end)
    spy = get_daily_bars_archive("SPY", max(start, ARCHIVE_START), end)
    return {d: (time(13, 0) if d in ARCHIVE_EARLY_CLOSES else time(16, 0)) for d in spy.index.date}


def _empty_bars() -> pd.DataFrame:
    return pd.DataFrame(columns=COLS, index=pd.DatetimeIndex([], tz=NY), dtype=float)


def _raw_to_frame(raw: list[dict]) -> pd.DataFrame:
    if not raw:
        return _empty_bars()
    df = pd.DataFrame(raw)
    idx = pd.DatetimeIndex(pd.to_datetime(df["t"], utc=True)).tz_convert(NY)
    out = pd.DataFrame({"open": df["o"], "high": df["h"], "low": df["l"], "close": df["c"], "volume": df["v"]})
    out.index = idx
    return regular_hours(out.astype(float).sort_index())


def get_bars_archive(symbol: str, start: date, end: date, fetch: bool = False, asof: date | None = None) -> pd.DataFrame:
    """1-minute regular-hours bars for archive sessions in [start, end]. Reads the symbol-year
    files; a missing year is fetched only with fetch=True (the bulk downloader fills the cache)."""
    _check_archive_range(end)
    start = max(start, ARCHIVE_START)
    closes = archive_session_closes(start, end)
    frames = []
    for y in range(start.year, end.year + 1):
        p = archive_path(symbol, y)
        if not p.exists():
            if not fetch:
                continue
            ArchiveDownloader().fetch_symbol_year(symbol, y, asof)
        f = pd.read_parquet(p)
        if not f.empty:
            frames.append(f)
    if not frames:
        return _empty_bars()
    df = pd.concat(frames).sort_index()
    d = df.index.date
    df = df[(d >= start) & (d <= end)]
    return trim_to_sessions(df, closes)


class RateLimiter:
    """At most `per_minute` calls in any rolling 60 s window (thread-safe)."""

    def __init__(self, per_minute: float) -> None:
        import threading
        from collections import deque

        self.per_minute = per_minute
        self.calls: deque[float] = deque()
        self.lock = threading.Lock()

    def wait(self) -> None:
        import time as _t

        while True:
            with self.lock:
                now = _t.monotonic()
                while self.calls and now - self.calls[0] > 60:
                    self.calls.popleft()
                if len(self.calls) < self.per_minute:
                    self.calls.append(now)
                    return
                sleep = 60 - (now - self.calls[0]) + 0.01
            _t.sleep(max(0.05, sleep))


class ArchiveDownloader:
    """Bulk, resumable downloads of regular-hours minute bars.

    Requests cover ONE session's regular hours (09:30-15:59) for up to `chunk` symbols, so a
    request returns at most chunk x 390 bars, which with chunk=25 is a single 10,000-bar page and
    contains no extended-hours bars (half the bars a whole-range request would page through).
    Every HTTP page goes through one rate limiter (`per_minute`, below Alpaca's free 200/min so a
    live session on the same key keeps headroom); a 429 backs off and retries.
    Units of work are (symbols chunk, year) for the archive and (symbols chunk, days) for the dev
    cache; finished files are skipped, so a killed run resumes where it stopped."""

    def __init__(self, per_minute: float = 150, chunk: int = 25, log=print) -> None:
        from alpaca.data.historical import StockHistoricalDataClient

        s = get_settings()
        check_paper_keys(s.alpaca_api_key)
        self.client = StockHistoricalDataClient(s.alpaca_api_key, s.alpaca_secret_key, raw_data=True)
        self.client._retry, self.client._retry_wait = 10, 15  # 429 / 5xx: wait 15 s, up to 10 times
        self.limiter = RateLimiter(per_minute)
        self.chunk = chunk
        self.log = log
        self.requests = 0
        orig = self.client._one_request

        def limited(*a, **k):
            self.limiter.wait()
            self.requests += 1
            return orig(*a, **k)

        self.client._one_request = limited

    # -- requests -------------------------------------------------------------------------------
    def _bars(self, symbols: list[str], start: pd.Timestamp, end: pd.Timestamp, asof: date | None) -> dict[str, list]:
        from alpaca.data.enums import Adjustment, DataFeed
        from alpaca.data.requests import StockBarsRequest
        from alpaca.data.timeframe import TimeFrame

        kw = dict(symbol_or_symbols=symbols, timeframe=TimeFrame.Minute, start=start.to_pydatetime(),
                  end=end.to_pydatetime(), feed=DataFeed.SIP, adjustment=Adjustment(ADJUSTMENT))
        if asof is not None:
            kw["asof"] = asof.isoformat()
        for attempt in range(6):
            try:
                return self.client.get_stock_bars(StockBarsRequest(**kw)) or {}
            except Exception as exc:  # network errors: back off and retry, then give up on this unit
                if attempt == 5:
                    raise
                self.log(f"  retry after {exc!r}")
                import time as _t

                _t.sleep(15 * (attempt + 1))
        return {}

    def _day_bars(self, symbols: list[str], d: date, asof: date | None) -> dict[str, pd.DataFrame]:
        s = pd.Timestamp(datetime.combine(d, time(9, 30)), tz=NY)
        e = pd.Timestamp(datetime.combine(d, time(15, 59, 59)), tz=NY)
        raw = self._bars(symbols, s, e, asof)
        return {sym: _raw_to_frame(raw.get(sym, [])) for sym in symbols}

    def fetch_symbol_year(self, symbol: str, year: int, asof: date | None = None) -> pd.DataFrame:
        """One symbol-year in one (paginated) range request. For odd symbols with their own asof."""
        lo = max(date(year, 1, 1), ARCHIVE_START)
        hi = min(date(year, 12, 31), ARCHIVE_END)
        raw = self._bars([symbol], pd.Timestamp(datetime.combine(lo, time(9, 30)), tz=NY),
                         pd.Timestamp(datetime.combine(hi, time(16, 0)), tz=NY), asof)
        df = _raw_to_frame(raw.get(symbol, []))
        df = df[df.index.date <= ARCHIVE_END]
        p = archive_path(symbol, year)
        p.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(p)
        return df

    # -- archive ---------------------------------------------------------------------------------
    def archive_year(self, symbols: list[str], year: int, asof: date | None, sessions: list[date]) -> dict[str, int]:
        """Download one year for `symbols` (one shared asof) by per-session chunked requests."""
        todo = [s for s in symbols if not archive_path(s, year).exists()]
        out: dict[str, int] = {}
        if len(todo) < 4:  # a handful of names: whole-year requests are cheaper than per-day ones
            for s in todo:
                out[s] = len(self.fetch_symbol_year(s, year, asof))
            return out
        days = [d for d in sessions if d.year == year and d <= ARCHIVE_END]
        for k in range(0, len(todo), self.chunk):
            part = todo[k:k + self.chunk]
            acc: dict[str, list[pd.DataFrame]] = {s: [] for s in part}
            for d in days:
                for s, f in self._day_bars(part, d, asof).items():
                    if not f.empty:
                        acc[s].append(f)
            for s in part:
                df = pd.concat(acc[s]).sort_index() if acc[s] else _empty_bars()
                p = archive_path(s, year)
                p.parent.mkdir(parents=True, exist_ok=True)
                df.to_parquet(p)
                out[s] = len(df)
        return out

    # -- dev-period cache (per symbol-day files, same layout as get_bars) --------------------------
    def dev_days(self, symbols: list[str], days: list[date], asof: date | None) -> int:
        """Fill the shared per-day cache (sip_split/<SYM>/<date>.parquet) for `symbols` x `days`;
        symbol-days already cached are skipped. Returns bars written."""
        today = pd.Timestamp.now(tz=NY).date()
        n = 0
        if len(symbols) < 4:  # a handful of names: one paginated range request each beats per-day requests
            days = [d for d in days if d < today]
            for s in symbols:
                need = [d for d in days if not _cache_path(s, d).exists()]
                if not need:
                    continue
                raw = self._bars([s], pd.Timestamp(datetime.combine(min(need), time(9, 30)), tz=NY),
                                 pd.Timestamp(datetime.combine(max(need), time(16, 0)), tz=NY), asof)
                f = _raw_to_frame(raw.get(s, []))
                by_day = {d: g for d, g in f.groupby(f.index.date)} if not f.empty else {}
                for d in need:
                    p = _cache_path(s, d)
                    p.parent.mkdir(parents=True, exist_ok=True)
                    g = by_day.get(d, f.iloc[0:0])
                    g.to_parquet(p)
                    n += len(g)
            return n
        for d in days:
            if d >= today:
                continue
            need = [s for s in symbols if not _cache_path(s, d).exists()]
            for k in range(0, len(need), self.chunk):
                part = need[k:k + self.chunk]
                for s, f in self._day_bars(part, d, asof).items():
                    p = _cache_path(s, d)
                    p.parent.mkdir(parents=True, exist_ok=True)
                    f.to_parquet(p)
                    n += len(f)
        return n
