"""Alpaca news headlines per symbol (free News API, v1beta1), cached as parquet.

One file per (symbol, calendar year) under `<cache_dir>/news_alpaca/<SYMBOL>/<YEAR>.parquet`, written
only after the whole year has been fetched, so an interrupted download resumes at the first missing
year. Only headline metadata is stored: id, created_at, updated_at, headline, symbols, source.
Article bodies and summaries are never stored.

The fetch never asks for anything at or after NEWS_END_EXCLUSIVE (the research holdout starts
2026-10-01), so the cache cannot contain holdout-period headlines.

Coverage caveat (checked 2026-12-24): on this account the API returns nothing before 2026-04-29;
everything after comes from one source (fiscal.ai). Years 2016-2025 are cached as empty files.

Causality: a headline counts for a decision at time t only if `created_at < t` (strictly). Use
`created_at`, never `updated_at`: an article edited after the decision would otherwise leak in.

Earnings flag: `is_earnings_headline` is a deliberately conservative keyword rule (precision over
recall); see EARNINGS_PATTERNS.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Iterable
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

NEWS_URL = "https://data.alpaca.markets/v1beta1/news"
NEWS_START_YEAR = 2016
NEWS_END_EXCLUSIVE = pd.Timestamp("2026-10-01", tz="America/New_York")  # research holdout start
COLUMNS = ["id", "created_at", "updated_at", "headline", "symbols", "source"]
PAGE_SIZE = 50
MIN_INTERVAL_S = 0.6  # <= 100 requests/min: half the free plan's 200/min (shared with other jobs)
MAX_RETRIES = 8


def _cache_dir() -> Path:
    from ..config import get_settings

    return get_settings().cache_dir / "news_alpaca"


def _year_path(symbol: str, year: int) -> Path:
    return _cache_dir() / symbol / f"{year}.parquet"


def empty_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": pd.Series(dtype="int64"),
            "created_at": pd.Series(dtype="datetime64[ns, UTC]"),
            "updated_at": pd.Series(dtype="datetime64[ns, UTC]"),
            "headline": pd.Series(dtype="object"),
            "symbols": pd.Series(dtype="object"),
            "source": pd.Series(dtype="object"),
        }
    )


def to_frame(items: Iterable[dict]) -> pd.DataFrame:
    """API article dicts -> frame with COLUMNS only (bodies/summaries dropped). symbols is a
    comma-joined string."""
    rows = [
        {
            "id": int(a["id"]),
            "created_at": a["created_at"],
            "updated_at": a.get("updated_at") or a["created_at"],
            "headline": a.get("headline") or "",
            "symbols": ",".join(a.get("symbols") or []),
            "source": a.get("source") or "",
        }
        for a in items
    ]
    if not rows:
        return empty_frame()
    df = pd.DataFrame(rows, columns=COLUMNS)
    df["created_at"] = pd.to_datetime(df["created_at"], utc=True)
    df["updated_at"] = pd.to_datetime(df["updated_at"], utc=True)
    return df.drop_duplicates("id").sort_values(["created_at", "id"]).reset_index(drop=True)


class _Session:
    """HTTP session with a minimum interval between requests and backoff on 429 / 5xx."""

    def __init__(self, min_interval: float = MIN_INTERVAL_S, sleep: Callable[[float], None] = time.sleep) -> None:
        import requests

        from ..broker import check_paper_keys
        from ..config import get_settings

        s = get_settings()
        check_paper_keys(s.alpaca_api_key)  # paper keys only, like every other data client
        self.http = requests.Session()
        self.http.headers.update({"APCA-API-KEY-ID": s.alpaca_api_key, "APCA-API-SECRET-KEY": s.alpaca_secret_key})
        self.min_interval = min_interval
        self.sleep = sleep
        self._last = 0.0
        self.requests = 0

    def get(self, params: dict) -> dict:
        delay = 2.0
        for _attempt in range(MAX_RETRIES):
            wait = self.min_interval - (time.monotonic() - self._last)
            if wait > 0:
                self.sleep(wait)
            self._last = time.monotonic()
            self.requests += 1
            try:
                r = self.http.get(NEWS_URL, params=params, timeout=30)
            except Exception:  # network hiccup: back off and retry
                self.sleep(delay)
                delay = min(delay * 2, 120)
                continue
            if r.status_code == 429 or r.status_code >= 500:
                retry_after = r.headers.get("Retry-After")
                self.sleep(float(retry_after) if retry_after and retry_after.isdigit() else delay)
                delay = min(delay * 2, 120)
                continue
            r.raise_for_status()
            return r.json()
        raise RuntimeError(f"news request failed after {MAX_RETRIES} tries: {params}")


def _iso(ts: pd.Timestamp) -> str:
    return ts.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")


def fetch_range(symbol: str, start: pd.Timestamp, end: pd.Timestamp, session: _Session) -> pd.DataFrame:
    """All headlines tagged with `symbol` with start <= created_at < end (end capped at the holdout)."""
    end = min(end, NEWS_END_EXCLUSIVE)
    if start >= end:
        return empty_frame()
    items: list[dict] = []
    token = None
    while True:
        params = {
            "symbols": symbol,
            "start": _iso(start),
            "end": _iso(end - pd.Timedelta(seconds=1)),  # the API's end is inclusive
            "limit": PAGE_SIZE,
            "sort": "asc",
            "include_content": "false",
            "exclude_contentless": "false",
        }
        if token:
            params["page_token"] = token
        j = session.get(params)
        items.extend(j.get("news") or [])
        token = j.get("next_page_token")
        if not token:
            break
    df = to_frame(items)
    return df[(df["created_at"] >= start) & (df["created_at"] < end)].reset_index(drop=True)


def _year_bounds(year: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    return (pd.Timestamp(f"{year}-01-01", tz="America/New_York"), pd.Timestamp(f"{year + 1}-01-01", tz="America/New_York"))


def last_complete_year() -> int:
    return (NEWS_END_EXCLUSIVE - pd.Timedelta(days=1)).year


def download(
    symbols: list[str],
    start_year: int = NEWS_START_YEAR,
    end_year: int | None = None,
    progress: Callable[[str], None] | None = print,
    session: _Session | None = None,
) -> dict[str, int]:
    """Fetch and cache every missing (symbol, year). Resumable: finished years are skipped.
    Returns headlines per symbol fetched in this call."""
    end_year = end_year or last_complete_year()
    session = session or _Session()
    out: dict[str, int] = {}
    t0 = time.time()
    for k, sym in enumerate(symbols, 1):
        n = 0
        for year in range(start_year, end_year + 1):
            p = _year_path(sym, year)
            if p.exists():
                continue
            lo, hi = _year_bounds(year)
            df = fetch_range(sym, lo, hi, session)
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix(".tmp")
            df.to_parquet(tmp)
            tmp.replace(p)  # atomic: a year file exists only once it is complete
            n += len(df)
        out[sym] = n
        if progress:
            progress(f"[{k}/{len(symbols)}] {sym}: +{n} headlines ({session.requests} requests, {time.time() - t0:.0f}s)")
    return out


def load_news(symbol: str, start_year: int = NEWS_START_YEAR, end_year: int | None = None) -> pd.DataFrame:
    """Cached headlines for `symbol` (whatever years are on disk), sorted by created_at."""
    end_year = end_year or last_complete_year()
    frames = [pd.read_parquet(p) for y in range(start_year, end_year + 1) if (p := _year_path(symbol, y)).exists()]
    frames = [f for f in frames if len(f)]
    if not frames:
        return empty_frame()
    df = pd.concat(frames, ignore_index=True)
    df["created_at"] = pd.to_datetime(df["created_at"], utc=True)
    df["updated_at"] = pd.to_datetime(df["updated_at"], utc=True)
    return df.drop_duplicates("id").sort_values(["created_at", "id"]).reset_index(drop=True)


def coverage(symbols: list[str]) -> pd.DataFrame:
    """Headlines per calendar year (rows) and number of symbols with any headline that year."""
    rows = []
    for s in symbols:
        df = load_news(s)
        if len(df):
            rows.append(pd.DataFrame({"year": df["created_at"].dt.tz_convert("America/New_York").dt.year, "symbol": s}))
    if not rows:
        return pd.DataFrame(columns=["headlines", "symbols"])
    a = pd.concat(rows)
    return pd.DataFrame({"headlines": a.groupby("year").size(), "symbols": a.groupby("year")["symbol"].nunique()})


# ---------------------------------------------------------------------------------------------
# Causal counts
# ---------------------------------------------------------------------------------------------
def count_before(created_at: pd.Series | np.ndarray, decision: pd.Timestamp | Iterable, lookback: pd.Timedelta) -> np.ndarray:
    """For each decision time t: number of events with t - lookback <= created_at < t.

    Strictly before t: an event stamped exactly at the decision time is NOT known yet."""
    ev = np.sort(pd.to_datetime(pd.Series(created_at), utc=True).to_numpy(dtype="datetime64[ns]"))
    single = isinstance(decision, (pd.Timestamp, datetime))
    t = pd.to_datetime(pd.Series([decision] if single else list(decision)), utc=True).to_numpy(dtype="datetime64[ns]")
    lo = t - np.timedelta64(int(lookback.total_seconds() * 1e9), "ns")
    n = np.searchsorted(ev, t, side="left") - np.searchsorted(ev, lo, side="left")
    return n


def news_before(df: pd.DataFrame, decision: pd.Timestamp, lookback: pd.Timedelta | None = None) -> pd.DataFrame:
    """Headlines known at `decision`: created_at < decision (and >= decision - lookback)."""
    t = pd.Timestamp(decision)
    t = t.tz_localize("America/New_York") if t.tzinfo is None else t
    m = df["created_at"] < t
    if lookback is not None:
        m &= df["created_at"] >= t - lookback
    return df[m]


# ---------------------------------------------------------------------------------------------
# Earnings-headline flag (conservative keyword rule)
# ---------------------------------------------------------------------------------------------
# v3 (2026-12-24), chosen before any R9 experiment ran. Hand-labelled random samples of 50 flagged
# headlines (fresh sample each time, PR #73): v1 (any "earnings"/"EPS"/"forecast" mention) 33/50,
# misses = release-date / call announcements and analyst notes; v2 (company reports results or
# changes guidance, no scheduling / analyst language) 40/50, misses = clinical-trial and meeting
# "results", macro outlooks; v3 also requires financial / quarterly results and excludes those:
# 42/50 on a third fresh sample (misses: 2 release-timing notices, 2 third-party outlooks, 2 other
# companies mis-tagged with the symbol by the feed, 2 segment / sector items). Not tuned further.
EARNINGS_PATTERNS = [
    r"\b(?:reports?|posts?|announces?|delivers?)\b.{0,80}\b(?:(?:financial|quarter|quarterly|earnings|year) results|(?:Q[1-4]|20\d\d) results|earnings|eps)\b",
    r"\breports?\b.{0,60}\b(?:quarter|Q[1-4])\b.{0,30}\b(?:revenue|sales|profit|loss|income)\b",
    r"\b(?:Q[1-4]|(?:first|second|third|fourth)[- ]quarter)\b.{0,30}\b(?:earnings|results|eps)\b.{0,20}\b(?:beat|miss|top|surpass|fall|rise|jump|drop|decline|mixed|strong|weak|record)",
    r"\bearnings (?:beat|miss|top|surpass|fall short)",
    r"\b(?:beats?|miss(?:es)?|tops?)\b.{0,40}\b(?:estimates|expectations|consensus)\b",
    r"\b(?:raises|lowers|cuts|reaffirms|reiterates|maintains|boosts|issues|withdraws|narrows|updates|initiates)\b.{0,40}\b(?:guidance|outlook)\b",
    r"\b(?:raises|lowers|cuts|reaffirms|reiterates|maintains|boosts|withdraws)\b.{0,30}\b(?:revenue|sales|profit|earnings) (?:forecast|outlook|guidance)\b",
    r"\bforecasts?\b.{0,20}\b(?:Q[1-4] )?(?:revenue|sales|profit|earnings)\b.{0,30}\b(?:above|below|ahead|short)\b",
]
# Scheduling, previews and third-party (analyst / investor) language: not the company's own results.
EARNINGS_EXCLUDE = [
    r"\b(?:release date|sets? date|schedules?|scheduled|conference call|webcast|presentation|to report|to announce|"
    r"will (?:report|announce|release|host)|to release|ahead of|preview|what to expect|date for)\b",
    r"\b(?:analysts?|price targets?|strategists?|projects?|projected|revises|rating|upgrades?|downgrades?|"
    r"initiates coverage|estimates? (?:for|on)|eps estimate|position|stake)\b",
    r"\bFDA guidance\b",
    r"\b(?:phase \d|phase [iv]+|trial|study|survey|pilot|meeting|vote|precious metals|gold|oil price|market outlook)\b",
]
_INC = re.compile("|".join(EARNINGS_PATTERNS), re.IGNORECASE)
_EXC = re.compile("|".join(EARNINGS_EXCLUDE), re.IGNORECASE)


def is_earnings_headline(headline: str) -> bool:
    """True when the headline reports results / guidance (not previews or call announcements)."""
    if not headline:
        return False
    return bool(_INC.search(headline)) and not _EXC.search(headline)


def earnings_flags(headlines: pd.Series) -> pd.Series:
    return headlines.fillna("").map(is_earnings_headline).astype(bool)

