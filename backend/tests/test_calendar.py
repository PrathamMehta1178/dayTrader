from datetime import date, time

import pandas as pd
import pytest

from daytrader.config import get_settings
from daytrader.data import calendar
from daytrader.data.calendar import Session
from daytrader.data.historical import trim_to_sessions
from daytrader.indicators import prepare
from daytrader.strategies import VWAPReversion

from .conftest import make_day


@pytest.fixture
def tmp_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(get_settings(), "cache_dir", tmp_path)
    return tmp_path


def _fake_sessions(start, end):
    days = [d.date() for d in pd.bdate_range(start, end) if d.date() != date(2025, 12, 25)]
    return [Session(d, time(9, 30), time(13, 0) if d == date(2025, 12, 24) else time(16, 0)) for d in days]


def test_sessions_cached_after_first_fetch(tmp_cache, monkeypatch):
    calls = []

    def fake_fetch(start, end):
        calls.append((start, end))
        return _fake_sessions(start, end)

    monkeypatch.setattr(calendar, "_fetch", fake_fetch)
    first = calendar.sessions(date(2025, 12, 22), date(2025, 12, 26))
    second = calendar.sessions(date(2025, 12, 23), date(2025, 12, 24))
    assert len(calls) == 1
    assert date(2025, 12, 25) not in {s.day for s in first}
    assert [s.day for s in second] == [date(2025, 12, 23), date(2025, 12, 24)]
    assert second[1].is_early_close and second[1].close == time(13, 0)


def test_trim_to_sessions_drops_holidays_and_post_early_close():
    df = pd.concat([make_day("2025-12-24", [100.0]), make_day("2025-12-25", [100.0])])
    out = trim_to_sessions(df, {date(2025, 12, 24): time(13, 0)})
    assert out.index.max().strftime("%Y-%m-%d %H:%M") == "2025-12-24 12:59"
    assert len(out) == 210


def test_minutes_to_close_respects_early_close():
    df = prepare(make_day("2025-12-24", [100.0]), closes={date(2025, 12, 24): time(13, 0)})
    assert df["minutes_to_close"].iloc[0] == 210
    df2 = prepare(make_day("2025-12-23", [100.0]))
    assert df2["minutes_to_close"].iloc[0] == 390


def test_vwap_reversion_blocked_near_early_close(hist):
    # Same shape as the long test, but placed so the trigger lands at 12:30 on a 13:00 close.
    flat = [100.0] * 120
    drop = list(pd.Series(range(60)).map(lambda k: 100 - 3 * k / 59))
    closes = flat + drop + [97.03]
    opens = flat + [100.0] + drop[:-1] + [96.98]
    day = make_day("2026-12-01", closes, opens=opens, spread=0.01)
    start = pd.Timestamp("2026-12-01", tz="America/New_York")
    normal = prepare(pd.concat([hist, day]))
    early = prepare(pd.concat([hist, day]), closes={date(2026, 12, 1): time(13, 0)})
    assert len(VWAPReversion().scan(normal, "T", start=start)) == 1
    assert VWAPReversion().scan(early, "T", start=start) == []
