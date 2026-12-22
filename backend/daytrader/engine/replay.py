"""Replay mode: drive the live engine with a past session's bars.

`ReplayBarFeed` has the same shape as `data.live.LiveBarFeed` (frames, add_listener,
warm-up, then bars one by one), but its bars come from historical SIP data, its clock
is fake (each bar is delivered at its close time), and it can run instantly or at N x
real time. The account is a stub (default: $100k paper account, nothing open), so a
replay never touches the broker.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime, time

import pandas as pd

from ..data.historical import COLS
from ..data.live import LiveBarFeed
from ..risk import AccountState

log = logging.getLogger("daytrader.engine.replay")

NY = "America/New_York"
BAR = pd.Timedelta(minutes=1)


class FakeClock:
    """Engine clock for replay and tests. Holds a tz-aware UTC datetime."""

    def __init__(self, now: datetime | pd.Timestamp) -> None:
        self.set(now)

    def set(self, now: datetime | pd.Timestamp) -> None:
        ts = pd.Timestamp(now)
        ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts
        self.now = ts.tz_convert("UTC").to_pydatetime()

    def __call__(self) -> datetime:
        return self.now


@dataclass
class StubAccount:
    """Fixed paper-account snapshot for replay: no broker calls. Pending proposal symbols
    come from the proposal store (the engine passes them in)."""

    equity: float = 100_000.0
    buying_power: float = 200_000.0
    open_positions: list[str] = field(default_factory=list)

    def __call__(self, pending: list[str]) -> AccountState:
        return AccountState(
            equity=self.equity,
            buying_power=self.buying_power,
            open_positions=list(self.open_positions),
            pending_proposal_symbols=list(pending),
            last_equity=self.equity,
        )


class ReplayBarFeed(LiveBarFeed):
    """Past-session bar source behind the LiveBarFeed interface."""

    def __init__(
        self,
        symbols: list[str],
        day: date,
        clock: FakeClock,
        speed: float = 0.0,
        history_days: int = 20,
        loader: Callable[[str, date, int], pd.DataFrame] | None = None,
        sleep: Callable[[float], object] | None = None,
        start: time | None = None,
    ) -> None:
        super().__init__(symbols, history_days=history_days)
        self.start = start  # bars of `day` before this time are warm-up, not replayed
        self.day = day
        self.clock = clock
        self.speed = speed
        self.loader = loader or _sip_loader
        self.sleep = sleep
        self.session_bars: dict[str, pd.DataFrame] = {}

    def warmup(self) -> None:
        for sym in self.symbols:
            bars = self.loader(sym, self.day, self.history_days)
            d = bars.index.date
            live = d == self.day
            if self.start is not None:
                live &= bars.index.time >= self.start
            self.frames[sym] = bars[(d <= self.day) & ~live][COLS]
            self.session_bars[sym] = bars[live][COLS]
            log.info("replay warm-up %s: %d history bars, %d session bars",
                     sym, len(self.frames[sym]), len(self.session_bars[sym]))

    def timeline(self) -> list[pd.Timestamp]:
        idx = pd.DatetimeIndex([], tz=NY)
        for b in self.session_bars.values():
            idx = idx.union(b.index)
        return list(idx)

    async def run_async(self) -> None:  # type: ignore[override]
        if not self.frames:
            self.warmup()
        # the market symbol first, so its context is current when others are scored
        order = sorted(self.symbols, key=lambda s: (s != "SPY", s))
        for ts in self.timeline():
            self.clock.set(ts + BAR)  # a 1-min bar is delivered when it closes
            for sym in order:
                bars = self.session_bars.get(sym)
                if bars is None or ts not in bars.index:
                    continue
                frame = self._append(sym, ts, bars.loc[ts, COLS].astype(float).to_dict())
                if frame is not None:
                    await self._notify(sym, frame)
            if self.speed and self.speed > 0:
                delay = 60.0 / self.speed
                if self.sleep is not None:
                    res = self.sleep(delay)
                    if inspect.isawaitable(res):
                        await res
                else:
                    await asyncio.sleep(delay)

    def run(self) -> None:
        asyncio.run(self.run_async())

    def stop(self) -> None:
        pass


def _sip_loader(symbol: str, day: date, history_days: int) -> pd.DataFrame:
    from ..data.historical import get_bars_with_history

    return get_bars_with_history(symbol, day, history_days, feed="sip")


def session_close(day: date, closes: dict[date, time]) -> datetime:
    t = closes.get(day, time(16, 0))
    return pd.Timestamp.combine(day, t).tz_localize(NY).tz_convert("UTC").to_pydatetime()


def run_replay(
    day: date,
    symbols: list[str],
    config=None,
    *,
    speed: float = 0.0,
    account: StubAccount | None = None,
    closes: dict[date, time] | None = None,
    loader=None,
    sleep=None,
    scorer=None,
    strategies=None,
    start: time | None = None,
):
    """Replay one past session through the engine. The proposal store must already be
    initialised (init_db). Returns the Engine (its .decisions list has every outcome).
    At the end the clock moves to the session close and stale proposals are expired."""
    from .core import Engine

    if day >= pd.Timestamp.now(tz=NY).date():
        raise ValueError(f"replay needs a past session, got {day}")
    if closes is None:
        from ..data.calendar import session_closes

        closes = session_closes(day - pd.Timedelta(days=60).to_pytimedelta(), day)
        if day not in closes:
            raise ValueError(f"{day} was not a trading session")
    open_ts = pd.Timestamp.combine(day, start or time(9, 30)).tz_localize(NY)
    clock = FakeClock(open_ts)
    engine = Engine(
        config, account=account or StubAccount(), clock=clock, closes=closes, scorer=scorer,
        strategies=strategies, mode="replay",
    )
    feed = ReplayBarFeed(symbols, day, clock, speed=speed, loader=loader, sleep=sleep, start=start)
    feed.add_listener(engine.on_bar)
    feed.warmup()
    feed.run()
    clock.set(session_close(day, closes))
    engine.expire_due(clock(), force=True)
    return engine
