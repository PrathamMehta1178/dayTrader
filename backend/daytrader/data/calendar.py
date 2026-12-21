"""US equity market calendar (holidays, early closes) from Alpaca, cached on disk.

Past sessions never change, so the cache is permanent for dates before today; anything
from today on is re-fetched.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, datetime, time

import pandas as pd

from ..config import get_settings

NY = "America/New_York"
REGULAR_CLOSE = time(16, 0)


@dataclass(frozen=True)
class Session:
    day: date
    open: time
    close: time

    @property
    def is_early_close(self) -> bool:
        return self.close < REGULAR_CLOSE

    @property
    def minutes(self) -> int:
        return (self.close.hour * 60 + self.close.minute) - (self.open.hour * 60 + self.open.minute)


def _cache_file():
    return get_settings().cache_dir / "calendar.json"


def _load_cache() -> dict[str, list[str]]:
    f = _cache_file()
    return json.loads(f.read_text()) if f.exists() else {}


def _save_cache(cache: dict[str, list[str]]) -> None:
    f = _cache_file()
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(cache, sort_keys=True))


def _as_time(v) -> time:
    if isinstance(v, datetime):
        return v.time()
    if isinstance(v, time):
        return v
    return time.fromisoformat(str(v))


def _fetch(start: date, end: date) -> list[Session]:
    from alpaca.trading.requests import GetCalendarRequest

    from ..broker import get_trading_client

    rows = get_trading_client().get_calendar(GetCalendarRequest(start=start, end=end))
    return [Session(r.date, _as_time(r.open), _as_time(r.close)) for r in rows]


def _merge(ranges: list[list[date]]) -> list[list[date]]:
    out: list[list[date]] = []
    for lo, hi in sorted(ranges):
        if out and lo <= out[-1][1] + pd.Timedelta(days=1).to_pytimedelta():
            out[-1][1] = max(out[-1][1], hi)
        else:
            out.append([lo, hi])
    return out


def sessions(start: date, end: date) -> list[Session]:
    """Trading sessions in [start, end], inclusive."""
    cache = _load_cache()
    today = pd.Timestamp.now(tz=NY).date()
    covered = [[date.fromisoformat(a), date.fromisoformat(b)] for a, b in cache.get("_covered", [])]
    is_covered = end < today and any(lo <= start and end <= hi for lo, hi in covered)

    if not is_covered:
        fetched = _fetch(start, end)
        for s in fetched:
            cache[s.day.isoformat()] = [s.open.isoformat(), s.close.isoformat()]
        last_past = min(end, today - pd.Timedelta(days=1).to_pytimedelta())
        if last_past >= start:  # only fully-elapsed dates are permanently cached
            covered = _merge(covered + [[start, last_past]])
            cache["_covered"] = [[a.isoformat(), b.isoformat()] for a, b in covered]
        _save_cache(cache)
        return sorted((s for s in fetched if start <= s.day <= end), key=lambda s: s.day)

    out = []
    for k, v in sorted(cache.items()):
        if k.startswith("_"):
            continue
        o, c = v
        d = date.fromisoformat(k)
        if start <= d <= end:
            out.append(Session(d, time.fromisoformat(o), time.fromisoformat(c)))
    return out


def session_closes(start: date, end: date) -> dict[date, time]:
    return {s.day: s.close for s in sessions(start, end)}
