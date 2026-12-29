"""Live headline collector: saves what Alpaca's news API shows, together with the moment WE first saw it.

Why: `created_at` says when an article was published, not when a program could have read it, and an edited article replaces the original. Neither can be
rebuilt later, so a fair test of news needs a record made at the time.

- `versions`: one row per version of an article (a new `updated_at` or changed text = a new version). Rows are never changed or deleted.
- `listening`: the stretches of time the collector was working. A stretch grows with every successful check; after an outage a new one starts. Outside these
  stretches "no news" means "we don't know", never "nothing happened".
- An article found late (after a start or an outage) keeps its true `first_seen`, and `backfill` = 1.

Seen on 2026-12-29: articles are stamped in batches just after :00 and :30, so this feed is up to half an hour behind and can't show fast reactions.

Headlines only: no summaries or article text. The file is separate from the trading database, and this module never touches proposals or orders.

HOLDOUT. Everything collected here is dated after 2026-10-01, inside the locked research period. `known_at` therefore refuses to answer until the user
has approved a fixed test design and the caller names it.
"""

from __future__ import annotations

import logging
import sqlite3
import time
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from .news import _iso

log = logging.getLogger(__name__)

EVERY_S = 60.0
OVERLAP = pd.Timedelta(hours=6)  # each check looks back this far, to catch edits and late arrivals
MAX_BACKFILL = pd.Timedelta(days=3)  # after a longer absence, older headlines are left out (they stay available from the API as history)
LATE = pd.Timedelta(minutes=5)
APPROVED_DESIGNS: frozenset[str] = frozenset()  # filled in only when the user approves a news test
SCHEMA = """
CREATE TABLE IF NOT EXISTS versions (
    id INTEGER NOT NULL, version INTEGER NOT NULL, headline TEXT NOT NULL, symbols TEXT NOT NULL, source TEXT NOT NULL,
    created_at TEXT NOT NULL, updated_at TEXT NOT NULL, first_seen TEXT NOT NULL, backfill INTEGER NOT NULL, PRIMARY KEY (id, version));
CREATE INDEX IF NOT EXISTS versions_first_seen ON versions (first_seen);
CREATE TABLE IF NOT EXISTS listening (
    run INTEGER PRIMARY KEY AUTOINCREMENT, started TEXT NOT NULL, last_ok TEXT NOT NULL, checks INTEGER NOT NULL, ended_because TEXT);
"""


class LockedPeriodError(RuntimeError):
    """The collected headlines belong to the locked research period."""


def default_path() -> Path:
    from ..config import BACKEND

    return BACKEND / "news_live.db"


def _now() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC")


def _text(ts) -> str:
    """UTC with a fixed width, so that text order is time order."""
    t = pd.Timestamp(ts)
    t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
    return t.strftime("%Y-%m-%dT%H:%M:%S.%fZ")


class NewsStore:
    def __init__(self, path: Path | str | None = None) -> None:
        self.path = Path(path or default_path())
        self.db = sqlite3.connect(self.path, timeout=30)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(SCHEMA)

    def close(self) -> None:
        self.db.close()

    def add(self, items: list[dict], seen: pd.Timestamp, fresh_from: pd.Timestamp) -> int:
        """Save unseen articles and new versions of known ones; returns how many rows were added. Anything updated before `fresh_from` wasn't
        watched as it happened and is marked as backfill."""
        n = 0
        with self.db:
            for a in items:
                created, updated = _text(a["created_at"]), _text(a.get("updated_at") or a["created_at"])
                row = (a.get("headline") or "", ",".join(sorted(a.get("symbols") or [])), a.get("source") or "")
                versions = self.db.execute("SELECT headline, symbols, source, updated_at FROM versions WHERE id = ? ORDER BY version", (int(a["id"]),)).fetchall()
                if versions and (versions[-1] == (*row, updated) or updated < versions[-1][3]):
                    continue  # nothing new, or an older copy than the one we already have
                self.db.execute("INSERT INTO versions VALUES (?,?,?,?,?,?,?,?,?)",
                                (int(a["id"]), len(versions) + 1, *row, created, updated, _text(seen), int(updated < _text(fresh_from))))
                n += 1
        return n

    def start(self, now: pd.Timestamp) -> int:
        with self.db:
            return self.db.execute("INSERT INTO listening (started, last_ok, checks) VALUES (?, ?, 1)", (_text(now), _text(now))).lastrowid

    def extend(self, run: int, now: pd.Timestamp) -> None:
        with self.db:
            self.db.execute("UPDATE listening SET last_ok = ?, checks = checks + 1 WHERE run = ?", (_text(now), run))

    def end(self, run: int, why: str) -> None:
        with self.db:
            self.db.execute("UPDATE listening SET ended_because = ? WHERE run = ?", (why, run))

    def last_ok(self) -> pd.Timestamp | None:
        v = self.db.execute("SELECT MAX(last_ok) FROM listening").fetchone()[0]
        return pd.Timestamp(v) if v else None

    def covered(self, start: pd.Timestamp, end: pd.Timestamp) -> bool:
        """Was the collector working for the whole window? False means missing data, which is not the same as no news."""
        return self.db.execute("SELECT 1 FROM listening WHERE started <= ? AND last_ok >= ? LIMIT 1", (_text(start), _text(end))).fetchone() is not None

    def status(self) -> dict:
        a, v, b = self.db.execute("SELECT COUNT(DISTINCT id), COUNT(*), COALESCE(SUM(backfill), 0) FROM versions").fetchone()
        runs = self.db.execute("SELECT started, last_ok, checks, ended_because FROM listening ORDER BY run DESC LIMIT 5").fetchall()
        return {"articles": a, "versions": v, "backfilled": b, "last_ok": self.last_ok(), "runs": runs}

    def known_at(self, t: pd.Timestamp, design: str | None = None) -> pd.DataFrame:
        """What we knew at time t: for each article the newest version first seen strictly before t."""
        if design not in APPROVED_DESIGNS:
            raise LockedPeriodError("live headlines fall in the locked research period; reading them needs a test design the user has approved")
        return self._known_at(t)

    def _known_at(self, t: pd.Timestamp) -> pd.DataFrame:
        d = pd.read_sql("SELECT * FROM versions WHERE first_seen < ? ORDER BY id, version", self.db, params=(_text(t),))
        return d.drop_duplicates("id", keep="last").reset_index(drop=True)


def fetch_since(get: Callable[[dict], dict], start: pd.Timestamp) -> list[dict]:
    """Every article updated since `start` (all symbols), page by page."""
    p = {"start": _iso(start), "limit": 50, "sort": "asc", "include_content": "false", "exclude_contentless": "false"}
    items: list[dict] = []
    while True:
        j = get(p)
        items += j.get("news") or []
        if not j.get("next_page_token"):
            return items
        p = p | {"page_token": j["next_page_token"]}


class OneTry:
    """One HTTP attempt per call. The collector does its own retrying, so that an outage ends a listening stretch instead of hiding inside a retry loop."""

    def __init__(self) -> None:
        import requests

        from ..broker import check_paper_keys
        from ..config import get_settings
        from .news import NEWS_URL

        s = get_settings()
        check_paper_keys(s.alpaca_api_key)
        self.url, self.http = NEWS_URL, requests.Session()
        self.http.headers.update({"APCA-API-KEY-ID": s.alpaca_api_key, "APCA-API-SECRET-KEY": s.alpaca_secret_key})

    def __call__(self, params: dict) -> dict:
        r = self.http.get(self.url, params=params, timeout=20)
        r.raise_for_status()
        return r.json()


def collect(store: NewsStore, get: Callable[[dict], dict], *, every: float = EVERY_S, checks: int | None = None, clock: Callable[[], pd.Timestamp] = _now,
            sleep: Callable[[float], None] = time.sleep) -> None:
    """Check for news every `every` seconds until interrupted (or `checks` times)."""
    run, last, n = None, store.last_ok(), 0
    try:
        while checks is None or n < checks:
            n += 1
            asked = clock()
            if run is not None and asked - last > pd.Timedelta(seconds=3 * every) + LATE:  # the computer slept
                store.end(run, "gap: no check for a while")
                run = None
            start = asked - OVERLAP if last is None else max(min(last, asked) - OVERLAP, asked - MAX_BACKFILL)
            try:
                items = fetch_since(get, start)
            except Exception as e:  # any failure is an outage: end the stretch, keep trying
                log.warning("news check failed (%s); headlines are being missed", type(e).__name__)
                if run is not None:
                    store.end(run, f"check failed: {type(e).__name__}")
                run = None
            else:
                seen = clock()  # after the answer arrived: we can't have known anything earlier
                added = store.add(items, seen, asked - LATE if run is None else last - LATE)
                if run is None:
                    run = store.start(seen)
                else:
                    store.extend(run, seen)
                last = seen
                if added:
                    log.info("%d new headlines or edits", added)
            if checks is None or n < checks:
                sleep(every)
    except KeyboardInterrupt:
        pass
    finally:
        if run is not None:
            store.end(run, "stopped")
