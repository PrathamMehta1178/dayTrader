"""#59 symbol-level risk checks: shortability, SSR (Rule 201), halts, earnings days.
All data is synthetic; no network."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace

import pandas as pd
import pytest

from daytrader.market_status import AlpacaMarketStatus, earnings_status, halt_status, load_earnings, ssr_status
from daytrader.risk import AccountState, MarketStatus, RiskConfig, evaluate
from daytrader.strategies.base import Setup

NY = "America/New_York"
NOW = datetime(2026, 12, 22, 15, 0, tzinfo=timezone.utc)  # 10:00 ET, Tuesday


def daily(rows):
    idx = pd.DatetimeIndex([pd.Timestamp(d, tz=NY) for d, _, _ in rows])
    return pd.DataFrame({"low": [lo for _, lo, _ in rows], "close": [c for _, _, c in rows]}, index=idx)


def setup(side="long", symbol="AAPL"):
    e, s, t = (100.0, 99.0, 102.0) if side == "long" else (100.0, 101.0, 98.0)
    return Setup(symbol, "orb", side, pd.Timestamp(NOW).tz_convert(NY), e, s, t)


def acct():
    return AccountState(equity=100_000.0, buying_power=400_000.0)


def check(dec, name):
    return next(c for c in dec.checks if c.name == name)


# ---------------------------------------------------------------- SSR


def test_ssr_triggered_today():
    on, why = ssr_status(daily([("2026-12-21", 95, 100)]), today_low=89.9)
    assert on is True and "today" in why


def test_ssr_carried_over_from_yesterday():
    prior = daily([("2026-12-18", 99, 100), ("2026-12-21", 89, 92)])
    on, why = ssr_status(prior, today_low=91.5)
    assert on is True and "yesterday" in why


def test_ssr_not_in_force():
    prior = daily([("2026-12-18", 99, 100), ("2026-12-21", 95, 97)])
    assert ssr_status(prior, today_low=96)[0] is False
    assert ssr_status(prior, today_low=None)[0] is None
    assert ssr_status(daily([]), today_low=50)[0] is None


# ---------------------------------------------------------------- earnings / halts


def test_earnings_file(tmp_path):
    f = tmp_path / "earn.csv"
    f.write_text("symbol,date\naapl,2026-12-22\nMSFT,2027-01-28\nBAD,notadate\n", encoding="utf-8")
    e = load_earnings(f)
    assert e["AAPL"] == {date(2026, 12, 22)} and "BAD" not in e
    assert earnings_status("AAPL", date(2026, 12, 22), e)[0] is True
    assert earnings_status("MSFT", date(2026, 12, 22), e)[0] is False
    assert earnings_status("NVDA", date(2026, 12, 22), e)[0] is None  # not in file: unknown
    assert load_earnings(tmp_path / "missing.csv") is None
    assert earnings_status("AAPL", date(2026, 12, 22), None)[0] is None


def test_halt_status():
    assert halt_status(NOW - timedelta(seconds=30), NOW, True, 300)[0] is False
    on, why = halt_status(NOW - timedelta(seconds=400), NOW, True, 300)
    assert on is True and "halt" in why
    assert halt_status(NOW - timedelta(hours=10), NOW, False, 300)[0] is False  # market closed
    assert halt_status(None, NOW, True, 300)[0] is None


# ---------------------------------------------------------------- risk.evaluate checks


def test_no_market_status_no_symbol_checks():
    names = {c.name for c in evaluate(setup("short"), acct(), NOW, 300, RiskConfig()).checks}
    assert not names & {"symbol_tradable", "not_halted", "shortable", "short_sale_restriction", "earnings_day"}


def test_short_requires_shortable_and_easy_to_borrow():
    ok = MarketStatus("AAPL", tradable=True, shortable=True, easy_to_borrow=True, ssr_active=False, halted=False)
    assert evaluate(setup("short"), acct(), NOW, 300, RiskConfig(), market=ok).approved
    for kw, word in [({"shortable": False}, "not shortable"), ({"easy_to_borrow": False}, "hard to borrow"),
                     ({"shortable": None, "easy_to_borrow": None}, "could not confirm")]:  # fmt: skip
        m = MarketStatus(**{**ok.to_dict(), **kw})
        dec = evaluate(setup("short"), acct(), NOW, 300, RiskConfig(), market=m)
        assert not dec.approved and word in check(dec, "shortable").detail


def test_long_ignores_shortability_and_ssr():
    m = MarketStatus("AAPL", tradable=True, shortable=False, easy_to_borrow=False, ssr_active=True, halted=False)
    dec = evaluate(setup("long"), acct(), NOW, 300, RiskConfig(), market=m)
    assert dec.approved
    assert not {"shortable", "short_sale_restriction"} & {c.name for c in dec.checks}


def test_ssr_blocks_or_flags_shorts():
    m = MarketStatus("AAPL", tradable=True, shortable=True, easy_to_borrow=True, ssr_active=True,
                     ssr_detail="triggered today", halted=False)  # fmt: skip
    dec = evaluate(setup("short"), acct(), NOW, 300, RiskConfig(), market=m)
    assert not dec.approved and "triggered today" in check(dec, "short_sale_restriction").detail
    dec = evaluate(setup("short"), acct(), NOW, 300, RiskConfig(block_shorts_under_ssr=False), market=m)
    assert dec.approved and "flag only" in check(dec, "short_sale_restriction").detail


def test_halted_or_untradable_blocks():
    m = MarketStatus("AAPL", tradable=True, halted=True, halt_detail="no trade for 400s")
    assert not evaluate(setup(), acct(), NOW, 300, RiskConfig(), market=m).approved
    m = MarketStatus("AAPL", tradable=False, halted=False)
    dec = evaluate(setup(), acct(), NOW, 300, RiskConfig(), market=m)
    assert not dec.approved and not check(dec, "symbol_tradable").passed


def test_earnings_flag_or_block():
    m = MarketStatus("AAPL", tradable=True, halted=False, earnings_today=True, earnings_detail="AAPL reports today")
    dec = evaluate(setup(), acct(), NOW, 300, RiskConfig(), market=m)
    assert dec.approved and "flag only" in check(dec, "earnings_day").detail
    assert not evaluate(setup(), acct(), NOW, 300, RiskConfig(earnings_day="block"), market=m).approved


def test_unknown_values_pass_and_say_unknown():
    dec = evaluate(setup(), acct(), NOW, 300, RiskConfig(), market=MarketStatus("AAPL"))
    assert dec.approved
    for name in ("symbol_tradable", "not_halted", "earnings_day"):
        assert check(dec, name).value == "unknown"
    assert dec.sizing["market_status"]["symbol"] == "AAPL"


def test_account_market_status_provider_used_and_failure_recorded():
    a = acct()
    a.market_status = lambda sym: MarketStatus(sym, tradable=False)
    assert not evaluate(setup(), a, NOW, 300, RiskConfig()).approved

    def boom(sym):
        raise ConnectionError("down")

    a.market_status = boom
    dec = evaluate(setup("short"), a, NOW, 300, RiskConfig())
    assert not dec.approved and "down" in check(dec, "shortable").detail  # shorts must confirm
    dec = evaluate(setup("long"), a, NOW, 300, RiskConfig())
    assert dec.approved  # longs: unknown passes, noted in the trail
    assert "down" in check(dec, "symbol_tradable").detail


# ---------------------------------------------------------------- Alpaca adapter (fakes)


class FakeTC:
    def __init__(self, asset=None, is_open=True):
        self.asset = asset or SimpleNamespace(tradable=True, status="active", shortable=True, easy_to_borrow=False)
        self.is_open = is_open
        self.orders = []

    def get_asset(self, symbol):
        return self.asset

    def get_clock(self):
        return SimpleNamespace(is_open=self.is_open)

    def submit_order(self, *a, **k):  # pragma: no cover - must never be called
        raise AssertionError("market status must not place orders")


class FakeDC:
    def __init__(self, price=90.0, at=NOW - timedelta(seconds=20), low=89.0):
        self.price, self.at, self.low = price, at, low

    def get_stock_latest_trade(self, req):
        return {req.symbol_or_symbols: SimpleNamespace(price=self.price, timestamp=self.at)}

    def get_stock_snapshot(self, req):
        bar = SimpleNamespace(low=self.low, timestamp=pd.Timestamp("2026-12-22 05:00", tz="UTC"))
        return {req.symbol_or_symbols: SimpleNamespace(daily_bar=bar)}


def test_alpaca_market_status(tmp_path):
    f = tmp_path / "e.csv"
    f.write_text("symbol,date\nAAPL,2026-12-22\n", encoding="utf-8")
    ms = AlpacaMarketStatus(
        FakeTC(), FakeDC(), clock=lambda: NOW, stale_seconds=300, earnings_file=f,
        daily_loader=lambda sym, a, b: daily([("2026-12-19", 99, 100), ("2026-12-21", 99, 100)]),
    )  # fmt: skip
    m = ms("aapl")
    assert m.symbol == "AAPL" and m.tradable and m.shortable and m.easy_to_borrow is False
    assert m.halted is False and m.ssr_active is True and m.earnings_today is True and not m.errors
    quick = ms("AAPL", full=False)
    assert quick.ssr_active is None and quick.earnings_today is None and quick.halted is False


def test_alpaca_market_status_errors_are_recorded():
    class Broken(FakeTC):
        def get_asset(self, symbol):
            raise ConnectionError("asset down")

    ms = AlpacaMarketStatus(Broken(is_open=True), FakeDC(at=NOW - timedelta(minutes=10)), clock=lambda: NOW,
                            stale_seconds=300, earnings_file=None, daily_loader=lambda *a: daily([]))  # fmt: skip
    m = ms("AAPL")
    assert m.tradable is None and any("asset down" in e for e in m.errors)
    assert m.halted is True
    assert m.ssr_active is None


@pytest.mark.parametrize("status,tradable", [("active", True), ("inactive", False)])
def test_inactive_asset_not_tradable(status, tradable):
    tc = FakeTC(SimpleNamespace(tradable=True, status=status, shortable=False, easy_to_borrow=False))
    ms = AlpacaMarketStatus(tc, FakeDC(), clock=lambda: NOW, earnings_file=None, daily_loader=lambda *a: daily([]))
    assert ms("AAPL", full=False).tradable is tradable
