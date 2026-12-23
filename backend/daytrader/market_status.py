"""Symbol-level market facts for the risk checks in #59, and the latest trade price.

    shortable / easy_to_borrow / tradable   Alpaca asset (trading API, read-only)
    short-sale restriction (SEC Rule 201)   daily bars: a 10% drop from the prior close
                                            triggers it for the rest of that day and the next
    suspected halt                          no trade for `halt_stale_seconds` while the
                                            market is open (also catches LULD pauses)
    earnings day                            a hand-maintained CSV (symbol,date): there is no
                                            reliable free earnings API, so a symbol that is
                                            not in the file is reported as "unknown"

The pure helpers (`ssr_status`, `load_earnings`, `earnings_status`, `halt_status`) carry
the logic and are unit-tested; `AlpacaMarketStatus` only fetches. It reads from the trading
client (which always comes from `broker.get_trading_client()`, paper only) and the market
data client; it never places orders.
"""

from __future__ import annotations

import csv
import logging
from collections.abc import Callable
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from .risk import MarketStatus

log = logging.getLogger(__name__)

NY = "America/New_York"
SSR_DROP = 0.10


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _val(v: Any) -> Any:
    return getattr(v, "value", v)


# ---------------------------------------------------------------- pure helpers


def ssr_status(prior: pd.DataFrame, today_low: float | None) -> tuple[bool | None, str]:
    """SEC Rule 201 from daily bars. `prior` holds completed sessions (columns low, close),
    oldest first, today excluded. Triggered today if today's low <= 90% of the prior close;
    still in force today if yesterday's low <= 90% of the close before it."""
    if prior is None or len(prior) == 0:
        return None, "no prior daily bars"
    prev_close = float(prior["close"].iloc[-1])
    limit = (1 - SSR_DROP) * prev_close
    if today_low is not None and today_low <= limit:
        return True, f"triggered today: low {today_low:.2f} <= 90% of prior close {prev_close:.2f}"
    if len(prior) >= 2:
        y_low, y_ref = float(prior["low"].iloc[-1]), float(prior["close"].iloc[-2])
        if y_low <= (1 - SSR_DROP) * y_ref:
            return True, f"carried over: yesterday's low {y_low:.2f} <= 90% of {y_ref:.2f}"
    if today_low is None:
        return None, "today's low unknown"
    return False, f"low {today_low:.2f} > {limit:.2f} (90% of prior close {prev_close:.2f})"


def load_earnings(path: Path | str | None) -> dict[str, set[date]] | None:
    """symbol -> earnings dates from a CSV with a header `symbol,date`. None if no file."""
    if path is None:
        return None
    p = Path(path)
    if not p.exists():
        return None
    out: dict[str, set[date]] = {}
    with p.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            sym, d = (row.get("symbol") or "").strip().upper(), (row.get("date") or "").strip()
            if not sym or not d or sym.startswith("#"):
                continue
            try:
                day = date.fromisoformat(d)
            except ValueError:
                log.warning("earnings file %s: bad date %r for %s", p, d, sym)
                continue
            out.setdefault(sym, set()).add(day)
    return out


def earnings_status(symbol: str, day: date, earnings: dict[str, set[date]] | None) -> tuple[bool | None, str]:
    if earnings is None:
        return None, "no earnings file configured (EARNINGS_FILE): unknown"
    dates = earnings.get(symbol.upper())
    if not dates:
        return None, f"{symbol.upper()} not in the earnings file: unknown"
    if day in dates:
        return True, f"{symbol.upper()} reports earnings on {day.isoformat()}"
    return False, f"not an earnings day (file lists {len(dates)} date(s))"


def halt_status(last_trade_at: datetime | None, now: datetime, market_open: bool | None, stale_seconds: float):
    """Suspected halt: market open and no trade for `stale_seconds`."""
    if market_open is False:
        return False, "market closed"
    if last_trade_at is None:
        return None, "no recent trade data"
    age = (now - last_trade_at).total_seconds()
    if market_open and age > stale_seconds:
        return True, f"no trade for {age:.0f}s (limit {stale_seconds:.0f}s): halt or LULD pause suspected"
    if market_open is None:
        return None, f"last trade {age:.0f}s ago; market open/closed unknown"
    return False, f"last trade {age:.0f}s ago"


# ---------------------------------------------------------------- Alpaca fetchers


def _data_client():
    from .data.historical import _client  # enforces paper keys

    return _client()


def latest_trade(symbol: str, data_client=None) -> tuple[float | None, datetime | None]:
    """Latest trade price and time (IEX feed, free plan)."""
    from alpaca.data.enums import DataFeed
    from alpaca.data.requests import StockLatestTradeRequest

    dc = data_client or _data_client()
    res = dc.get_stock_latest_trade(StockLatestTradeRequest(symbol_or_symbols=symbol, feed=DataFeed.IEX))
    t = res.get(symbol) if isinstance(res, dict) else res
    if t is None:
        return None, None
    ts = pd.Timestamp(t.timestamp)
    ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts
    return float(t.price), ts.to_pydatetime()


class AlpacaMarketStatus:
    """Callable symbol -> MarketStatus. Every input is injectable for tests."""

    def __init__(
        self,
        trading_client=None,
        data_client=None,
        *,
        clock: Callable[[], datetime] = _utcnow,
        stale_seconds: float | None = None,
        earnings_file: Path | str | None = None,
        daily_loader: Callable[[str, date, date], pd.DataFrame] | None = None,
    ) -> None:
        from .config import get_settings

        s = get_settings()
        self._tc = trading_client
        self._dc = data_client
        self.clock = clock
        self.stale_seconds = s.halt_stale_seconds if stale_seconds is None else stale_seconds
        self.earnings_file = s.earnings_file if earnings_file is None else earnings_file
        self.daily_loader = daily_loader

    @property
    def tc(self):
        if self._tc is None:
            from .broker import get_trading_client

            self._tc = get_trading_client()
        return self._tc

    @property
    def dc(self):
        if self._dc is None:
            self._dc = _data_client()
        return self._dc

    def _daily(self, symbol: str, start: date, end: date) -> pd.DataFrame:
        if self.daily_loader is not None:
            return self.daily_loader(symbol, start, end)
        from .data.daily import get_daily_bars

        return get_daily_bars(symbol, start, end)

    def __call__(self, symbol: str, full: bool = True) -> MarketStatus:
        """Everything for `symbol`. With full=False only tradable/halt (cheap: used by the
        halt watcher every few seconds)."""
        symbol = symbol.upper()
        now = self.clock()
        today = pd.Timestamp(now).tz_convert(NY).date()
        m = MarketStatus(symbol)

        try:
            a = self.tc.get_asset(symbol)
            status = str(_val(getattr(a, "status", "active")) or "active").lower()
            m.tradable = bool(getattr(a, "tradable", False)) and status == "active"
            m.shortable = bool(getattr(a, "shortable", False))
            m.easy_to_borrow = bool(getattr(a, "easy_to_borrow", False))
        except Exception as e:
            m.errors.append(f"asset lookup failed: {type(e).__name__}: {e}")

        price, last_at = None, None
        try:
            price, last_at = latest_trade(symbol, self.dc)
        except Exception as e:
            m.errors.append(f"latest trade failed: {type(e).__name__}: {e}")
        market_open = None
        try:
            market_open = bool(self.tc.get_clock().is_open)
        except Exception as e:
            m.errors.append(f"market clock failed: {type(e).__name__}: {e}")
        m.halted, m.halt_detail = halt_status(last_at, now, market_open, self.stale_seconds)
        if not full:
            return m

        try:
            prior = self._daily(symbol, today - timedelta(days=10), today - timedelta(days=1))
            today_low = None
            try:
                from alpaca.data.enums import DataFeed
                from alpaca.data.requests import StockSnapshotRequest

                snap = self.dc.get_stock_snapshot(StockSnapshotRequest(symbol_or_symbols=symbol, feed=DataFeed.IEX))
                snap = snap.get(symbol) if isinstance(snap, dict) else snap
                bar = getattr(snap, "daily_bar", None)
                if bar is not None and pd.Timestamp(bar.timestamp).tz_convert(NY).date() == today:
                    today_low = float(bar.low)
            except Exception as e:
                m.errors.append(f"snapshot failed: {type(e).__name__}: {e}")
            if price is not None and last_at is not None and pd.Timestamp(last_at).tz_convert(NY).date() == today:
                today_low = price if today_low is None else min(today_low, price)
            m.ssr_active, m.ssr_detail = ssr_status(prior, today_low)
        except Exception as e:
            m.errors.append(f"SSR check failed: {type(e).__name__}: {e}")

        try:
            m.earnings_today, m.earnings_detail = earnings_status(symbol, today, load_earnings(self.earnings_file))
        except Exception as e:
            m.errors.append(f"earnings file unreadable: {type(e).__name__}: {e}")
        return m
