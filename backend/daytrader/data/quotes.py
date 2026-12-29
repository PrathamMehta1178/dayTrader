"""Point-in-time bid and ask from Alpaca's historical SIP quotes, cached in one SQLite file.

`QuoteStore.fetch` answers "what was the best bid and ask at time T?" with one small request per lookup (last quote at or before T). `fetch_stops` finds
the first trade at or beyond a stop price inside one minute. Every answer is saved, including "no quote", so a killed download resumes where it stopped.
Times are UTC nanoseconds. Nothing at or after the research holdout can be requested.
"""

from __future__ import annotations

import sqlite3
import threading
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from .historical import RateLimiter

URL = "https://data.alpaca.markets/v2/stocks"
HOLDOUT = pd.Timestamp("2026-10-01", tz="America/New_York")
LOOKBACK_S = 300
SCHEMA = """
CREATE TABLE IF NOT EXISTS quotes (symbol TEXT, t INTEGER, bid REAL, ask REAL, bid_size REAL, ask_size REAL, quoted_at INTEGER,
                                   conditions TEXT, PRIMARY KEY (symbol, t)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS stops (symbol TEXT, minute INTEGER, side TEXT, level REAL, t INTEGER, PRIMARY KEY (symbol, minute, side, level)) WITHOUT ROWID;
"""


def ns(ts: pd.Timestamp) -> int:
    return int(ts.tz_convert("UTC").as_unit("ns").value)


def iso(t: int) -> str:
    return pd.Timestamp(t, unit="ns", tz="UTC").strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def check_time(t: int) -> None:
    if t >= ns(HOLDOUT):
        raise ValueError(f"{iso(t)} belongs to the locked holdout (2026-10-01 onward)")


def default_path() -> Path:
    from ..config import get_settings

    return get_settings().cache_dir / "sip_quotes_r15" / "quotes.sqlite"


class Http:
    """Rate-limited GET with backoff. Paper keys only, like every other data client."""

    def __init__(self, per_minute: float = 140) -> None:
        import requests

        from ..broker import check_paper_keys
        from ..config import get_settings

        s = get_settings()
        check_paper_keys(s.alpaca_api_key)
        self.headers = {"APCA-API-KEY-ID": s.alpaca_api_key, "APCA-API-SECRET-KEY": s.alpaca_secret_key}
        self.limiter, self.local, self.requests = RateLimiter(per_minute), threading.local(), requests

    def __call__(self, path: str, params: dict) -> dict:
        if not hasattr(self.local, "s"):
            self.local.s = self.requests.Session()
            self.local.s.headers.update(self.headers)
        delay = 5.0
        for _ in range(12):
            self.limiter.wait()
            try:
                r = self.local.s.get(f"{URL}/{path}", params=params, timeout=30)
            except self.requests.RequestException:
                r = None
            if r is not None and r.status_code < 500 and r.status_code != 429:
                if r.status_code in (400, 404, 422) and "symbol" in r.text.lower():
                    return {}  # a ticker the API doesn't know: saved as "no quote"
                r.raise_for_status()
                return r.json()
            time.sleep(delay)
            delay = min(delay * 2, 120)
        raise RuntimeError(f"no answer from Alpaca for {path} {params}")


class QuoteStore:
    def __init__(self, path: Path | None = None, get: Callable[[str, dict], dict] | None = None) -> None:
        self.path = Path(path or default_path())
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path, check_same_thread=False, timeout=60)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(SCHEMA)
        self.lock, self._get = threading.Lock(), get

    @property
    def get(self) -> Callable[[str, dict], dict]:
        if self._get is None:
            self._get = Http()
        return self._get

    def _save(self, sql: str, row: tuple) -> None:
        with self.lock:
            self.db.execute(sql, row)
            self.db.commit()

    def _run(self, todo: list, one: Callable, threads: int, progress, what: str) -> int:
        t0, done = time.time(), 0
        with ThreadPoolExecutor(threads) as ex:
            for _ in ex.map(one, todo):
                done += 1
                if progress and done % 1000 == 0:
                    progress(f"{what}: {done:,} of {len(todo):,} ({time.time() - t0:.0f}s)")
        return done

    # keys: (symbol, t, asof) -- asof is the date used to resolve renamed tickers, or None
    def fetch(self, keys: Iterable[tuple[str, int, str | None]], threads: int = 3, progress=None) -> int:
        have = set(self.db.execute("SELECT symbol, t FROM quotes"))
        todo = [k for k in dict.fromkeys(keys) if (k[0], k[1]) not in have]
        for _, t, _ in todo:
            check_time(t)

        def one(k):
            sym, t, asof = k
            p = {"start": iso(t - LOOKBACK_S * 10**9), "end": iso(t), "limit": 1, "sort": "desc", "feed": "sip"} | ({"asof": asof} if asof else {})
            q = (self.get(f"{sym}/quotes", p).get("quotes") or [None])[0]
            row = (sym, t) + ((None,) * 6 if q is None else
                              (q["bp"], q["ap"], q["bs"], q["as"], ns(pd.Timestamp(q["t"])), ",".join(q.get("c") or [])))
            if q is not None and row[6] > t:
                raise ValueError(f"{sym}: quote after the requested time")
            self._save("INSERT OR REPLACE INTO quotes VALUES (?,?,?,?,?,?,?,?)", row)

        return self._run(todo, one, threads, progress, "quotes")

    # keys: (symbol, minute start, side of the position, raw stop price, asof)
    def fetch_stops(self, keys: Iterable[tuple[str, int, str, float, str | None]], threads: int = 3, progress=None) -> int:
        have = set(self.db.execute("SELECT symbol, minute, side, level FROM stops"))
        todo = [k for k in dict.fromkeys(keys) if k[:4] not in have]
        for k in todo:
            check_time(k[1])

        def one(k):
            sym, m, side, level, asof = k
            p = {"start": iso(m), "end": iso(m + 60 * 10**9 - 1000), "limit": 10000, "feed": "sip"} | ({"asof": asof} if asof else {})
            hit = None
            while hit is None:
                j = self.get(f"{sym}/trades", p)
                for x in j.get("trades") or []:
                    if (x["p"] <= level) if side == "long" else (x["p"] >= level):
                        hit = ns(pd.Timestamp(x["t"]))
                        break
                if not j.get("next_page_token"):
                    break
                p = p | {"page_token": j["next_page_token"]}
            self._save("INSERT OR REPLACE INTO stops VALUES (?,?,?,?,?)", (sym, m, side, level, hit))

        return self._run(todo, one, threads, progress, "stop times")

    def quotes(self) -> pd.DataFrame:
        return pd.read_sql("SELECT * FROM quotes", self.db).set_index(["symbol", "t"])

    def stops(self) -> dict[tuple, int | None]:
        return {r[:4]: r[4] for r in self.db.execute("SELECT * FROM stops")}
