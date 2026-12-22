"""Real-time 1-minute bars from Alpaca's free IEX websocket.

Keeps one rolling DataFrame per symbol: warmed up with IEX history (prior sessions + today
so far), then extended bar by bar. Listeners are called with (symbol, frame) after every
new regular-hours bar. The proposal engine (Phase 3) will be the main listener.

Note: IEX is a single exchange (a few % of total volume). Warm-up uses the same feed so that
relative volume compares IEX against IEX.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
from collections.abc import Awaitable, Callable
from datetime import time
from typing import Any

import pandas as pd

from ..broker import check_paper_keys
from ..config import get_settings
from .historical import COLS, NY, get_bars_with_history

log = logging.getLogger(__name__)

Listener = Callable[[str, pd.DataFrame], Awaitable[None] | None]


class LiveBarFeed:
    def __init__(self, symbols: list[str], history_days: int = 20, max_days_kept: int = 30) -> None:
        self.symbols = [s.upper() for s in symbols]
        self.history_days = history_days
        self.max_days_kept = max_days_kept
        self.frames: dict[str, pd.DataFrame] = {}
        self.listeners: list[Listener] = []
        self._stream = None

    def add_listener(self, fn: Listener) -> None:
        self.listeners.append(fn)

    def warmup(self) -> None:
        today = pd.Timestamp.now(tz=NY).date()
        for sym in self.symbols:
            self.frames[sym] = get_bars_with_history(sym, today, self.history_days, feed="iex")
            log.info("warmed up %s with %d bars", sym, len(self.frames[sym]))

    def _append(self, symbol: str, ts: pd.Timestamp, ohlcv: dict[str, float]) -> pd.DataFrame | None:
        """Add one bar; returns the updated frame, or None if the bar was ignored."""
        t = ts.time()
        if not (time(9, 30) <= t < time(16, 0)):
            return None
        frame = self.frames.get(symbol)
        row = pd.DataFrame([ohlcv], index=pd.DatetimeIndex([ts]), columns=COLS)
        if frame is None or frame.empty:
            frame = row
        elif ts in frame.index:
            frame.loc[ts, COLS] = row.iloc[0]  # corrected/late bar replaces the old one
        elif ts > frame.index[-1]:
            frame = pd.concat([frame, row])
        else:
            frame = pd.concat([frame, row]).sort_index()
        days = pd.Index(frame.index.date).unique()
        if len(days) > self.max_days_kept:
            frame = frame[frame.index.date >= days[-self.max_days_kept]]
        self.frames[symbol] = frame
        return frame

    async def on_bar(self, bar: Any) -> None:
        ts = pd.Timestamp(bar.timestamp)
        ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts
        ts = ts.tz_convert(NY)
        ohlcv = {k: float(getattr(bar, k)) for k in COLS}
        frame = self._append(bar.symbol, ts, ohlcv)
        if frame is None:
            return
        await self._notify(bar.symbol, frame)

    async def _notify(self, symbol: str, frame: pd.DataFrame) -> None:
        for fn in self.listeners:
            try:
                res = fn(symbol, frame)
                if inspect.isawaitable(res):
                    await res
            except Exception:
                log.exception("listener failed for %s", symbol)

    def _make_stream(self):
        from alpaca.data.enums import DataFeed
        from alpaca.data.live import StockDataStream

        s = get_settings()
        check_paper_keys(s.alpaca_api_key)
        stream = StockDataStream(s.alpaca_api_key, s.alpaca_secret_key, feed=DataFeed.IEX)
        stream.subscribe_bars(self.on_bar, *self.symbols)
        return stream

    def run(self) -> None:
        """Blocking: warm up, then stream until interrupted. alpaca-py reconnects on drops."""
        self.warmup()
        self._stream = self._make_stream()
        self._stream.run()

    async def run_async(self) -> None:
        """For use inside an existing event loop (the API server in Phase 4)."""
        await asyncio.to_thread(self.warmup)
        self._stream = self._make_stream()
        await self._stream._run_forever()

    def stop(self) -> None:
        if self._stream is not None:
            self._stream.stop()
