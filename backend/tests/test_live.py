import asyncio
from types import SimpleNamespace

import pandas as pd

from daytrader.data.live import LiveBarFeed

from .conftest import make_day


def _bar(sym, ts_utc, close, volume=100.0):
    return SimpleNamespace(
        symbol=sym, timestamp=pd.Timestamp(ts_utc, tz="UTC").to_pydatetime(),
        open=close, high=close + 0.1, low=close - 0.1, close=close, volume=volume,
    )


def test_appends_regular_hours_bars_and_notifies():
    feed = LiveBarFeed(["AAPL"])
    feed.frames["AAPL"] = make_day("2026-12-18", [100.0]).iloc[:30]  # up to 09:59 ET
    seen = []
    feed.add_listener(lambda sym, frame: seen.append((sym, len(frame))))

    asyncio.run(feed.on_bar(_bar("AAPL", "2026-12-18 15:00", 101.0)))  # 10:00 ET
    assert seen == [("AAPL", 31)]
    assert feed.frames["AAPL"].index[-1] == pd.Timestamp("2026-12-18 10:00", tz="America/New_York")
    assert feed.frames["AAPL"]["close"].iloc[-1] == 101.0


def test_ignores_extended_hours_and_replaces_duplicates():
    feed = LiveBarFeed(["AAPL"])
    feed.frames["AAPL"] = make_day("2026-12-18", [100.0]).iloc[:30]
    calls = []

    async def listener(sym, frame):
        calls.append(len(frame))

    feed.add_listener(listener)
    asyncio.run(feed.on_bar(_bar("AAPL", "2026-12-18 13:00", 99.0)))  # 08:00 ET premarket
    assert calls == []
    asyncio.run(feed.on_bar(_bar("AAPL", "2026-12-18 14:59", 105.0)))  # 09:59 ET again
    assert calls == [30]
    assert feed.frames["AAPL"]["close"].iloc[-1] == 105.0


def test_listener_errors_do_not_break_others():
    feed = LiveBarFeed(["MSFT"])
    ok = []
    feed.add_listener(lambda s, f: 1 / 0)
    feed.add_listener(lambda s, f: ok.append(s))
    asyncio.run(feed.on_bar(_bar("MSFT", "2026-12-18 15:00", 400.0)))
    assert ok == ["MSFT"]
