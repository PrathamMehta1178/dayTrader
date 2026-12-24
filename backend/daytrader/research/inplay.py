"""R9 "stocks in play" daily scanner (issue #73).

One row per (symbol, session), computed as of a decision time `asof` (default 09:35 ET) from data
available then:

- gap_pct: today's official open vs the prior session's close, from split-adjusted daily bars (a
  split never shows up as a gap). The open prints at 09:30, before the decision.
- adr_pct: mean daily range (high - low) / close over the prior 14 completed sessions.
- gap_adr: |gap| in units of ADR.
- vol5 / relvol5: volume of the 1-minute bars that START before `asof` (09:30..09:34 for 09:35)
  vs the mean of the same window over the prior 20 sessions (at least 10 with data). Needs minute
  bars: NaN where there are none (2016-2023 until R8's minute archive exists).
- news_8k: SEC 8-K filings (any item) accepted in the 18 h before `asof` (strictly before).
- earn_8k: an 8-K with Item 2.02 (earnings release) accepted after the prior session's 16:00 ET
  close and before `asof` (covers weekends and pre-market releases).
- news_alp / earn_alp: the same from Alpaca headlines (created_at < asof; the earnings-headline rule
  in data/news.py). Alpaca coverage starts 2026-04-29, so these are 0 before that.
- score: the pre-registered scanner score (exp_r9.py, SCORE):
      min(gap_adr, 4) + log2(clip(relvol5, 0.25, 64)) + 0.5 * (news_8k >= 1) + 1.0 * earn
  where earn = earn_8k or earn_alp. NaN without minute data.

The premarket-volume field from the issue is not included: it needs an extended-hours minute fetch
(`data.historical.regular_hours` drops premarket), i.e. a second bulk minute download.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import date, time, timedelta
from functools import lru_cache

import numpy as np
import pandas as pd

NY = "America/New_York"
ETFS = ("SPY", "QQQ", "IWM", "DIA")
ADR_DAYS = 14
RELVOL_DAYS = 20
RELVOL_MIN_DAYS = 10
NEWS_LOOKBACK = pd.Timedelta(hours=18)
PRIOR_CLOSE = time(16, 0)
DEV_START = date(2024, 1, 2)
DEV_END = date(2026, 9, 30)
ARCHIVE_END = date(2023, 12, 29)


def score_formula(gap_adr, relvol5, news, earn) -> np.ndarray:
    """Pre-registered scanner score (see module docstring)."""
    gap_adr = np.minimum(np.asarray(gap_adr, dtype=float), 4.0)
    rv = np.log2(np.clip(np.asarray(relvol5, dtype=float), 0.25, 64.0))
    return gap_adr + rv + 0.5 * (np.asarray(news) >= 1) + 1.0 * np.asarray(earn, dtype=bool)


# ---------------------------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------------------------
@lru_cache(maxsize=1024)
def load_daily_full(symbol: str) -> pd.DataFrame:
    """Continuous split-adjusted daily bars 2016-01 .. DEV_END: the pre-dev archive (<= 2023-12-29)
    joined to the dev cache (2024-01-02 ..). Never contains a row after DEV_END."""
    from ..data.daily import get_daily_bars, get_daily_bars_archive

    a = get_daily_bars_archive(symbol, date(2016, 1, 1), ARCHIVE_END)
    d = get_daily_bars(symbol, DEV_START, DEV_END)
    df = pd.concat([a, d[d.index > pd.Timestamp(ARCHIVE_END, tz=NY)]]).sort_index()
    df = df[~df.index.duplicated(keep="last")]
    return df[df.index <= pd.Timestamp(DEV_END, tz=NY)]


def daily_features(daily: pd.DataFrame) -> pd.DataFrame:
    """gap_pct, adr_pct, prev_close, prev_day per session; row t uses the open of t and completed
    sessions before t only."""
    out = pd.DataFrame(index=daily.index)
    prev_close = daily["close"].shift(1)
    out["open"] = daily["open"]
    out["prev_close"] = prev_close
    out["gap_pct"] = (daily["open"] / prev_close - 1) * 100
    rng = (daily["high"] - daily["low"]) / daily["close"] * 100
    out["adr_pct"] = rng.rolling(ADR_DAYS, min_periods=5).mean().shift(1)
    out["gap_adr"] = out["gap_pct"].abs() / out["adr_pct"].where(out["adr_pct"] > 0)  # flat (no-trade) history: NaN
    out["prev_day"] = pd.Series(daily.index, index=daily.index).shift(1)
    return out


def first_window_volume(bars: pd.DataFrame, asof: time = time(9, 35)) -> pd.Series:
    """Per session: volume of minute bars that start at or after 09:30 and strictly before `asof`.
    A bar stamped `asof` (09:35) covers 09:35-09:36 and is not complete at the decision."""
    if bars is None or bars.empty:
        return pd.Series(dtype=float)
    t = bars.index.time
    sel = bars[(t >= time(9, 30)) & (t < asof)]
    v = sel.groupby(sel.index.date)["volume"].sum()
    v.index = pd.DatetimeIndex(pd.to_datetime(v.index)).tz_localize(NY)
    return v.astype(float)


def relative_volume(v: pd.Series, days: int = RELVOL_DAYS, min_days: int = RELVOL_MIN_DAYS) -> pd.Series:
    """v_t / mean(v over the prior `days` sessions with data); prior sessions only."""
    base = v.rolling(days, min_periods=min_days).mean().shift(1)
    return v / base.where(base > 0)


def count_in_windows(events: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Number of events e with lo <= e < hi, per window (all datetime64[ns] UTC)."""
    if len(events) == 0:
        return np.zeros(len(lo), dtype=int)
    return np.searchsorted(events, hi, side="left") - np.searchsorted(events, lo, side="left")


def _utc_ns(ts: pd.DatetimeIndex | pd.Series) -> np.ndarray:
    return pd.DatetimeIndex(ts).tz_convert("UTC").tz_localize(None).to_numpy(dtype="datetime64[ns]")


def _events_ns(ts) -> np.ndarray:
    s = pd.to_datetime(pd.Series(ts), utc=True)
    return np.sort(s.dt.tz_localize(None).to_numpy(dtype="datetime64[ns]"))


def catalyst_counts(
    sessions: pd.DatetimeIndex,
    prev_days: pd.Series,
    asof: time,
    news_times,
    earn_times,
) -> tuple[np.ndarray, np.ndarray]:
    """(news count in [asof - 18h, asof), earnings count in [prior session 16:00, asof)) per session."""
    t = pd.DatetimeIndex([pd.Timestamp.combine(d.date(), asof) for d in sessions]).tz_localize(NY)
    pc = pd.DatetimeIndex(
        [pd.Timestamp.combine((p if pd.notna(p) else d - pd.Timedelta(days=1)).date(), PRIOR_CLOSE) for d, p in zip(sessions, prev_days)]
    ).tz_localize(NY)
    hi = _utc_ns(t)
    lo_news = _utc_ns(t - NEWS_LOOKBACK)
    lo_earn = _utc_ns(pc)
    return (
        count_in_windows(_events_ns(news_times), lo_news, hi),
        count_in_windows(_events_ns(earn_times), lo_earn, hi),
    )


# ---------------------------------------------------------------------------------------------
# Minute bars: dev cache, plus R8's 2016-2023 archive when it exists
# ---------------------------------------------------------------------------------------------
def minute_archive_loader() -> Callable[[str, date, date], pd.DataFrame] | None:
    """R8's pre-dev minute archive function, if R8 has merged one (we never download it here)."""
    from ..data import historical

    for name in ("get_bars_archive", "get_minute_bars_archive", "get_bars_pre_dev"):
        f = getattr(historical, name, None)
        if callable(f):
            return f
    return None


def load_first5(symbol: str, start: date, end: date, asof: time = time(9, 35)) -> pd.Series:
    """First-window volume per session from whatever minute data exists in [start, end]."""
    from ..data.historical import get_bars

    parts = []
    if end >= DEV_START:
        lo = max(start, date(2023, 11, 15))  # the shared dev minute cache starts 2023-11-15
        parts.append(first_window_volume(get_bars(symbol, lo, min(end, DEV_END)), asof))
    if start <= ARCHIVE_END:
        f = minute_archive_loader()
        if f is not None:
            try:
                parts.append(first_window_volume(f(symbol, start, min(end, ARCHIVE_END)), asof))
            except Exception:  # archive incomplete for this symbol: leave NaN
                pass
    parts = [p for p in parts if len(p)]
    if not parts:
        return pd.Series(dtype=float)
    v = pd.concat(parts).sort_index()
    return v[~v.index.duplicated(keep="last")]


# ---------------------------------------------------------------------------------------------
# Scanner table
# ---------------------------------------------------------------------------------------------
def scan_symbol(
    symbol: str,
    daily: pd.DataFrame,
    first5: pd.Series | None,
    edgar: pd.DataFrame | None,
    news: pd.DataFrame | None,
    asof: time = time(9, 35),
) -> pd.DataFrame:
    """Scanner rows for one symbol (every session of `daily` with a prior session)."""
    from ..data.news import earnings_flags

    f = daily_features(daily)
    f = f[f["prev_close"].notna()]
    if f.empty:
        return pd.DataFrame()
    if first5 is not None and len(first5):
        v = first5.reindex(daily.index)
        rv = relative_volume(first5).reindex(daily.index)
        f["vol5"] = v.reindex(f.index).to_numpy()
        f["relvol5"] = rv.reindex(f.index).to_numpy()
    else:
        f["vol5"] = np.nan
        f["relvol5"] = np.nan
    e = edgar if edgar is not None else pd.DataFrame(columns=["accepted_at", "is_earnings"])
    n8, e8 = catalyst_counts(
        f.index, f["prev_day"], asof, e["accepted_at"], e.loc[e["is_earnings"].astype(bool), "accepted_at"] if len(e) else []
    )
    nw = news if news is not None else pd.DataFrame(columns=["created_at", "headline"])
    earn_h = nw.loc[earnings_flags(nw["headline"]).to_numpy(), "created_at"] if len(nw) else []
    na, ea = catalyst_counts(f.index, f["prev_day"], asof, nw["created_at"], earn_h)
    f["news_8k"] = n8
    f["earn_8k"] = e8 >= 1
    f["news_alp"] = na
    f["earn_alp"] = ea >= 1
    f["earn"] = f["earn_8k"] | f["earn_alp"]
    f["score"] = score_formula(f["gap_adr"], f["relvol5"], f["news_8k"], f["earn"])
    f.loc[f["relvol5"].isna() | f["gap_adr"].isna(), "score"] = np.nan
    f.insert(0, "symbol", symbol)
    f.index.name = "day"
    return f.reset_index().drop(columns=["prev_day"])


def build_scan(
    symbols: list[str],
    asof: time = time(9, 35),
    start: date = date(2016, 1, 4),
    end: date = DEV_END,
    with_minutes: bool = True,
    progress: Callable[[str], None] | None = None,
) -> pd.DataFrame:
    """Scanner rows for every symbol and session in [start, end] (ETFs excluded)."""
    from ..data.edgar import load_8k
    from ..data.news import load_news

    rows = []
    for k, sym in enumerate(symbols, 1):
        if sym in ETFS:
            continue
        daily = load_daily_full(sym)
        if daily.empty:
            continue
        first5 = load_first5(sym, start - timedelta(days=45), end, asof) if with_minutes else None
        s = scan_symbol(sym, daily, first5, load_8k(sym), load_news(sym), asof)
        if len(s):
            d = s["day"].dt.date
            rows.append(s[(d >= start) & (d <= end)])
        if progress:
            progress(f"scan {k}/{len(symbols)} {sym}")
    out = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    if len(out):
        out = out.sort_values(["day", "symbol"]).reset_index(drop=True)
        out["rank"] = out.groupby("day")["score"].rank(ascending=False, method="first")
    return out


def top_k(scan: pd.DataFrame, k: int = 3) -> pd.DataFrame:
    """The k best-scored names per day (finite scores only)."""
    s = scan[scan["score"].notna()]
    return s[s["rank"] <= k]
