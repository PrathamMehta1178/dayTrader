"""Paper bracket execution (#28) and approval re-validation (#27). Every broker is a fake:
no network, no orders (paper or otherwise)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from daytrader import broker
from daytrader import proposals as P
from daytrader.api import events
from daytrader.api.app import create_app
from daytrader.broker import PAPER_BASE_URL, LiveTradingRefused, assert_paper_client
from daytrader.config import Settings
from daytrader.execution.alpaca import HaltWatcher, PaperExecutor, client_order_id
from daytrader.execution.revalidate import Revalidator
from daytrader.proposals.db import make_engine
from daytrader.proposals.models import Base
from daytrader.risk import AccountState, MarketStatus, RiskConfig, evaluate
from daytrader.strategies.base import Setup

NY = "America/New_York"
T0 = datetime(2026, 12, 22, 15, 0, tzinfo=timezone.utc)  # 10:00 ET


@pytest.fixture
def sf():
    engine = make_engine("sqlite://")
    Base.metadata.create_all(engine)
    yield sessionmaker(engine, expire_on_commit=False)
    engine.dispose()


@pytest.fixture(autouse=True)
def clean_bus():
    events.bus.reset()
    yield
    events.bus.reset()


def new(sf, symbol="AAPL", side="long", shares_equity=100_000.0, ttl=30, now=T0, status=None):
    entry, stop, target = (100.0, 99.0, 102.0) if side == "long" else (100.0, 101.0, 98.0)
    setup = Setup(symbol, "orb", side, pd.Timestamp(now).tz_convert(NY), entry, stop, target)
    dec = evaluate(setup, AccountState(equity=shares_equity, buying_power=4 * shares_equity), now, 120, RiskConfig())
    with sf() as s:
        p = P.create_from_setup(setup, dec, ttl_minutes=ttl, now=now, session=s)
        if status in ("APPROVED", "SUBMITTED"):
            P.approve(p.id, "trader", now=now, session=s)
        s.commit()
        return p.id


def get(sf, pid):
    with sf() as s:
        return P.get(pid, session=s)


class FakeTrading:
    """Records every write. `_base_url` is what assert_paper_client inspects."""

    def __init__(self, base_url=PAPER_BASE_URL):
        self._base_url = base_url
        self.submitted = []
        self.cancelled = []
        self.closed = []
        self.by_client_id = {}
        self.by_id = {}
        self.closed_orders = []
        self.submit_error = None
        self.record_on_error = False

    def submit_order(self, req):
        self.submitted.append(req)
        o = SimpleNamespace(id=f"ord-{len(self.submitted)}", client_order_id=req.client_order_id, symbol=req.symbol,
                            status="accepted", legs=[])  # fmt: skip
        if self.submit_error is not None:
            if self.record_on_error:
                self.by_client_id[req.client_order_id] = o
            raise self.submit_error
        self.by_client_id[req.client_order_id] = o
        self.by_id[o.id] = o
        return o

    def get_order_by_client_id(self, coid):
        if coid not in self.by_client_id:
            raise RuntimeError("order not found")
        return self.by_client_id[coid]

    def get_order_by_id(self, oid, filter=None):
        return self.by_id[oid]

    def cancel_order_by_id(self, oid):
        self.cancelled.append(oid)

    def get_orders(self, filter=None):
        self.last_filter = filter
        return list(self.closed_orders)


def executor(sf, client, **kw):
    kw.setdefault("clock", lambda: T0)
    return PaperExecutor(sf, lambda: client, **kw)


# ---------------------------------------------------------------- paper-only guard


def test_assert_paper_client_refuses_anything_but_paper():
    assert_paper_client(SimpleNamespace(_base_url=PAPER_BASE_URL))
    for bad in ("https://api.alpaca.markets", None, "", "https://paper-api.alpaca.markets.evil.com"):
        with pytest.raises(LiveTradingRefused):
            assert_paper_client(SimpleNamespace(_base_url=bad))
    with pytest.raises(LiveTradingRefused):
        assert_paper_client(object())


def test_real_factory_builds_a_paper_client(monkeypatch):
    """broker.get_trading_client() (no network on construction) passes the guard."""
    monkeypatch.setattr(broker, "get_settings", lambda: Settings(_env_file=None, alpaca_api_key="PKTEST", alpaca_secret_key="x"))
    broker.get_trading_client.cache_clear()
    try:
        assert_paper_client(broker.get_trading_client())
    finally:
        broker.get_trading_client.cache_clear()


def test_execution_refuses_when_client_is_not_paper(sf):
    pid = new(sf, status="APPROVED")
    live = FakeTrading(base_url="https://api.alpaca.markets")
    assert executor(sf, live).submit(pid) is None
    assert live.submitted == []  # nothing was sent
    p = get(sf, pid)
    assert p.status == "CANCELLED" and "paper" in p.events[-1].note


def test_execution_module_uses_only_the_broker_factory():
    import inspect

    from daytrader.execution import alpaca as mod

    src = inspect.getsource(mod)
    assert "TradingClient(" not in src and "paper=False" not in src
    assert "get_trading_client()" in src


# ---------------------------------------------------------------- submit


def test_submit_sends_one_bracket_order(sf):
    pid = new(sf, status="APPROVED")
    c = FakeTrading()
    oid = executor(sf, c).submit(pid)
    assert oid == "ord-1" and len(c.submitted) == 1
    req = c.submitted[0]
    p = get(sf, pid)
    assert str(req.order_class.value) == "bracket" and req.side.value == "buy" and req.qty == p.shares
    assert req.limit_price == 100.0 and req.take_profit.limit_price == 102.0 and req.stop_loss.stop_price == 99.0
    assert req.time_in_force.value == "day" and req.client_order_id == client_order_id(p)
    assert p.status == "SUBMITTED" and p.order.broker_order_id == "ord-1"


def test_short_market_entry(sf):
    pid = new(sf, side="short", status="APPROVED")
    c = FakeTrading()
    executor(sf, c, entry_type="market").submit(pid)
    req = c.submitted[0]
    assert req.side.value == "sell" and req.type.value == "market"
    assert req.take_profit.limit_price == 98.0 and req.stop_loss.stop_price == 101.0


def test_submit_is_idempotent(sf):
    pid = new(sf, status="APPROVED")
    c = FakeTrading()
    ex = executor(sf, c)
    assert ex.submit(pid) == "ord-1"
    assert ex.submit(pid) is None  # already SUBMITTED
    assert len(c.submitted) == 1 and len(get(sf, pid).orders) == 1


def test_submit_reuses_order_already_at_broker(sf):
    """Crash between submit and mark_submitted: the retry finds the order by client id."""
    pid = new(sf, status="APPROVED")
    c = FakeTrading()
    c.by_client_id[client_order_id(get(sf, pid))] = SimpleNamespace(id="earlier", symbol="AAPL")
    assert executor(sf, c).submit(pid) == "earlier"
    assert c.submitted == [] and get(sf, pid).order.broker_order_id == "earlier"


def test_submit_ignores_non_approved(sf):
    pid = new(sf)  # PROPOSED
    c = FakeTrading()
    assert executor(sf, c).submit(pid) is None and c.submitted == []
    assert get(sf, pid).status == "PROPOSED"


def test_broker_rejection_cancels(sf):
    pid = new(sf, status="APPROVED")
    c = FakeTrading()
    c.submit_error = RuntimeError("insufficient buying power")
    assert executor(sf, c).submit(pid) is None
    p = get(sf, pid)
    assert p.status == "CANCELLED" and "insufficient buying power" in p.events[-1].note


def test_submit_error_but_order_exists(sf):
    pid = new(sf, status="APPROVED")
    c = FakeTrading()
    c.submit_error, c.record_on_error = TimeoutError("read timeout"), True
    assert executor(sf, c).submit(pid) == "ord-1"
    assert get(sf, pid).status == "SUBMITTED"


def test_missing_keys_cancels(sf):
    pid = new(sf, status="APPROVED")

    def no_keys():
        raise RuntimeError("ALPACA_API_KEY is not set.")

    assert PaperExecutor(sf, no_keys).submit(pid) is None
    assert get(sf, pid).status == "CANCELLED"


# ---------------------------------------------------------------- sync


def submitted(sf, c, side="long"):
    pid = new(sf, side=side, status="APPROVED")
    executor(sf, c).submit(pid)
    return pid, c.by_id["ord-1"]


def leg(i, type_, status="new", price=None, at=None):
    return SimpleNamespace(id=f"leg{i}", type=type_, status=status, filled_avg_price=price, filled_at=at, side="sell")


def test_sync_fill_then_target(sf):
    c = FakeTrading()
    pid, o = submitted(sf, c)
    ex = executor(sf, c)
    assert ex.sync() == 0  # still working
    o.status, o.filled_qty, o.filled_avg_price, o.filled_at = "filled", "10", "100.05", T0 + timedelta(minutes=1)
    o.legs = [leg(1, "limit"), leg(2, "stop", status="held")]
    assert ex.sync() == 1
    p = get(sf, pid)
    assert p.status == "FILLED" and p.order.filled_avg_price == 100.05 and p.order.filled_qty == 10
    o.legs[0].status, o.legs[0].filled_avg_price, o.legs[0].filled_at = "filled", "102", T0 + timedelta(minutes=9)
    o.legs[1].status = "canceled"
    assert ex.sync() == 1
    p = get(sf, pid)
    assert p.status == "CLOSED" and p.order.exit_reason == "target"
    assert p.order.realized_pnl == pytest.approx((102 - 100.05) * 10)
    assert ex.sync() == 0  # nothing left to do


def test_sync_stop_on_short(sf):
    c = FakeTrading()
    pid, o = submitted(sf, c, side="short")
    o.status, o.filled_qty, o.filled_avg_price, o.filled_at = "filled", "5", "100", T0
    o.legs = [leg(1, "limit", "canceled"), leg(2, "stop", "filled", "101", T0 + timedelta(minutes=3))]
    executor(sf, c).sync()
    p = get(sf, pid)
    assert p.status == "CLOSED" and p.order.exit_reason == "stop" and p.order.realized_pnl == -5.0


def test_sync_entry_cancelled_without_fill(sf):
    c = FakeTrading()
    pid, o = submitted(sf, c)
    o.status, o.filled_qty = "expired", "0"
    assert executor(sf, c).sync() == 1
    p = get(sf, pid)
    assert p.status == "CANCELLED" and "expired" in p.events[-1].note


def test_sync_entry_timeout_cancels_once(sf):
    c = FakeTrading()
    pid, o = submitted(sf, c)
    later = PaperExecutor(sf, lambda: c, entry_timeout_minutes=15, clock=lambda: T0 + timedelta(minutes=16))
    later.sync()
    later.sync()
    assert c.cancelled == ["ord-1"]
    assert get(sf, pid).status == "SUBMITTED"  # until the broker reports it cancelled
    o.status, o.filled_qty = "canceled", "0"
    later.sync()
    assert get(sf, pid).status == "CANCELLED"


def test_sync_timeout_refuses_non_paper_client(sf):
    c = FakeTrading()
    submitted(sf, c)
    c._base_url = "https://api.alpaca.markets"
    later = PaperExecutor(sf, lambda: c, clock=lambda: T0 + timedelta(hours=1))
    with pytest.raises(LiveTradingRefused):
        later.sync()
    assert c.cancelled == []


def test_sync_manual_close(sf):
    c = FakeTrading()
    pid, o = submitted(sf, c)
    o.status, o.filled_qty, o.filled_avg_price, o.filled_at = "filled", "10", "100", T0
    o.legs = [leg(1, "limit", "canceled"), leg(2, "stop", "canceled")]
    ex = executor(sf, c)
    ex.sync()
    assert get(sf, pid).status == "FILLED"  # no exit order found yet
    c.closed_orders = [
        SimpleNamespace(id="leg1", side="sell", status="canceled", filled_avg_price=None),
        SimpleNamespace(id="x9", side="sell", status="filled", filled_avg_price="100.7", filled_at=T0 + timedelta(minutes=5)),
    ]
    ex.sync()
    p = get(sf, pid)
    assert p.status == "CLOSED" and p.order.exit_reason == "manual" and p.order.realized_pnl == pytest.approx(7.0)


def test_partial_fill_then_cancel_is_filled_with_partial_qty(sf):
    c = FakeTrading()
    pid, o = submitted(sf, c)
    o.status, o.filled_qty, o.filled_avg_price, o.filled_at = "canceled", "3", "100", T0
    executor(sf, c).sync()
    p = get(sf, pid)
    assert p.status == "FILLED" and p.order.filled_qty == 3


# ---------------------------------------------------------------- halt watcher (#59)


def test_halt_watcher_expires_pending(sf):
    a = new(sf, "AAPL")
    b = new(sf, "MSFT")
    status = {
        "AAPL": MarketStatus("AAPL", tradable=True, halted=True, halt_detail="no trade for 400s"),
        "MSFT": MarketStatus("MSFT", tradable=True, halted=False),
    }
    done = HaltWatcher(sf, lambda s: status[s], clock=lambda: T0).tick()
    assert done == [a]
    assert get(sf, a).status == "EXPIRED" and "halt" in get(sf, a).events[-1].note
    assert get(sf, b).status == "PROPOSED"


# ---------------------------------------------------------------- re-validation (#27)


def account(open_positions=(), equity=100_000.0, pnl=0.0, bp=None, market=None):
    def f(pending):
        a = AccountState(equity=equity, buying_power=bp if bp is not None else 4 * equity, realized_pnl_today=pnl,
                         open_positions=list(open_positions), pending_proposal_symbols=list(pending))  # fmt: skip
        a.market_status = market
        return a

    return f


def reval(price=100.1, age=5, **kw):
    acct = kw.pop("account", account())
    return Revalidator(
        price=lambda sym: (price, T0 - timedelta(seconds=age)) if price is not None else (None, None),
        account=acct,
        minutes_to_close=lambda now: 300.0,
        risk_config=RiskConfig(),
        **kw,
    )


def proposal(sf, **kw):
    return get(sf, new(sf, **kw))


def test_reval_ok(sf):
    p = proposal(sf)
    rv = reval()(p, T0, [])
    assert rv.ok and rv.shares == p.shares and rv.price == 100.1
    assert {c.name for c in rv.checks} >= {"price_available", "price_fresh", "stop_not_hit", "target_not_hit", "drift", "risk", "size"}


@pytest.mark.parametrize(
    "price,failed",
    [(100.3, "drift"), (99.7, "drift"), (98.9, "stop_not_hit"), (102.1, "target_not_hit")],
)
def test_reval_stale_price_expires(sf, price, failed):
    rv = reval(price=price)(proposal(sf), T0, [])
    assert rv.outcome == "expire" and failed in {c.name for c in rv.checks if not c.passed}


def test_reval_short_direction(sf):
    p = proposal(sf, side="short")
    assert reval(price=99.9)(p, T0, []).ok
    assert reval(price=101.2)(p, T0, []).outcome == "expire"  # through the stop


def test_reval_refuses_on_stale_quote_or_no_price(sf):
    p = proposal(sf)
    assert reval(age=900)(p, T0, []).outcome == "refuse"
    rv = reval(price=None)(p, T0, [])
    assert rv.outcome == "refuse" and rv.reasons[0].startswith("price_available")


def test_reval_rechecks_risk_limits(sf):
    p = proposal(sf)
    # max positions: two open + one other pending proposal = 3 = limit
    rv = reval(account=account(open_positions=["MSFT", "NVDA"]))(p, T0, ["AMD"])
    assert rv.outcome == "refuse" and "max_open_positions" in rv.message()
    rv = reval(account=account(pnl=-2_500))(p, T0, [])
    assert rv.outcome == "refuse" and "daily_loss_limit" in rv.message()
    # the proposal's own symbol does not block itself
    assert reval()(p, T0, []).ok


def test_reval_reduces_size_to_buying_power(sf):
    p = proposal(sf)
    rv = reval(account=account(bp=5_000))(p, T0, [])
    assert rv.ok and rv.shares == 50 < p.shares


def test_reval_size_override(sf):
    p = proposal(sf)
    assert reval()(p, T0, [], shares_override=10).shares == 10
    rv = reval()(p, T0, [], shares_override=p.shares + 1)
    assert rv.outcome == "refuse" and "override" in rv.message()


def test_reval_market_entry_sizes_at_current_price(sf):
    p = proposal(sf)  # 0.5% of 100k = $500 risk; limit: R = 1.00 -> 500 shares, capped by 25% value
    rv = reval(price=99.5, entry_type="market", max_drift_r=1.0)(p, T0, [])
    assert rv.ok and rv.risk["sizing"]["entry"] == 99.5 and rv.risk["sizing"]["risk_per_share"] == 0.5


def test_reval_runs_symbol_checks(sf):
    p = proposal(sf, side="short")
    m = MarketStatus("AAPL", tradable=True, shortable=True, easy_to_borrow=False, halted=False)
    rv = reval(account=account(market=lambda s: m))(p, T0, [])
    assert rv.outcome == "refuse" and "hard to borrow" in rv.message()


# ---------------------------------------------------------------- API wiring


@pytest.fixture
def api(sf):
    clients = []

    def make(**kw):
        kw.setdefault("poll_interval", None)
        c = TestClient(create_app(Settings(_env_file=None), sf, clock=lambda: T0, **kw))
        c.__enter__()
        clients.append(c)
        return c

    yield make
    for c in clients:
        c.__exit__(None, None, None)


def test_api_approve_revalidates_and_executes(sf, api):
    pid = new(sf)
    broker_ = FakeTrading()
    ex = executor(sf, broker_)
    c = api(revalidator=reval(), on_approved=ex.submit)
    r = c.post(f"/api/proposals/{pid}/approve", json={"note": "looks good"})
    assert r.status_code == 200, r.text
    # the background task (on_approved) ran after the response
    p = get(sf, pid)
    assert p.status == "SUBMITTED" and len(broker_.submitted) == 1
    assert p.trail["revalidation"][0]["outcome"] == "ok"
    approved = next(e for e in p.events if e.to_status == "APPROVED")
    assert "looks good" in approved.note and "re-check ok" in approved.note
    # approving again: 409, still one order
    assert c.post(f"/api/proposals/{pid}/approve").status_code == 409
    assert len(broker_.submitted) == 1


def test_api_approve_stale_price_expires(sf, api):
    pid = new(sf)
    ex_calls = []
    c = api(revalidator=reval(price=101.0), on_approved=ex_calls.append)
    r = c.post(f"/api/proposals/{pid}/approve")
    assert r.status_code == 409
    d = r.json()["detail"]
    assert d["error"] == "stale_price" and d["status"] == "EXPIRED" and "drift" in d["message"]
    p = get(sf, pid)
    assert p.status == "EXPIRED" and "approval refused" in p.events[-1].note
    assert p.trail["revalidation"][0]["outcome"] == "expire" and ex_calls == []


def test_api_approve_refused_stays_proposed(sf, api):
    pid = new(sf)
    c = api(revalidator=reval(account=account(pnl=-5_000)))
    r = c.post(f"/api/proposals/{pid}/approve")
    assert r.status_code == 409 and r.json()["detail"]["error"] == "revalidation_failed"
    assert r.json()["detail"]["revalidation"]["outcome"] == "refuse"
    p = get(sf, pid)
    assert p.status == "PROPOSED"
    ev = p.events[-1]
    assert ev.from_status == ev.to_status == "PROPOSED" and "daily_loss_limit" in ev.note
    # the dashboard can still approve once the condition clears
    c.app.state.revalidator = reval()
    assert c.post(f"/api/proposals/{pid}/approve").status_code == 200


def test_api_size_override(sf, api):
    pid = new(sf)
    c = api(revalidator=reval())
    r = c.post(f"/api/proposals/{pid}/approve", json={"shares": 7})
    assert r.status_code == 200 and r.json()["shares"] == 7


def test_api_size_override_without_revalidator_cannot_grow(sf, api):
    pid = new(sf)
    c = api()
    shares = get(sf, pid).shares
    assert c.post(f"/api/proposals/{pid}/approve", json={"shares": shares + 1}).status_code == 409
    assert c.post(f"/api/proposals/{pid}/approve", json={"shares": 3}).json()["shares"] == 3


def test_background_loops_run(sf):
    import time

    ticks = []
    app = create_app(Settings(_env_file=None), sf, poll_interval=None, background=[(0.01, lambda: ticks.append(1))])
    with TestClient(app):
        time.sleep(0.2)
    assert ticks


# ---------------------------------------------------------------- positions page endpoints (#29)


class FakeAccountBroker(FakeTrading):
    def __init__(self, base_url=PAPER_BASE_URL, close_failures=0):
        super().__init__(base_url)
        self.open_orders = [SimpleNamespace(id="leg-tp"), SimpleNamespace(id="leg-sl")]
        self.close_failures = close_failures
        self.calls = []

    def get_orders(self, filter=None):
        self.last_filter = filter
        return list(self.open_orders)

    def close_position(self, symbol):
        self.calls.append(("close", symbol))
        if self.close_failures:
            self.close_failures -= 1
            raise RuntimeError("insufficient qty available")
        return SimpleNamespace(id="close-1", symbol=symbol, side="sell", type="market", status="accepted", qty="10")

    def get_account(self):
        return SimpleNamespace(equity="100250", last_equity="100000")

    def get_all_positions(self):
        return [SimpleNamespace(symbol="AAPL", unrealized_pl="40", unrealized_intraday_pl="30")]


def test_close_position_cancels_legs_then_closes(sf, api):
    b = FakeAccountBroker(close_failures=1)
    c = api(trading_client_factory=lambda: b)
    c.app.state.sleep = lambda s: None
    r = c.post("/api/positions/aapl/close")
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["cancelled_orders"] == ["leg-tp", "leg-sl"] and j["close_order"]["id"] == "close-1"
    assert b.cancelled == ["leg-tp", "leg-sl"] and b.calls == [("close", "AAPL"), ("close", "AAPL")]
    assert b.last_filter.symbols == ["AAPL"]


def test_close_position_refuses_non_paper(sf, api):
    b = FakeAccountBroker(base_url="https://api.alpaca.markets")
    c = api(trading_client_factory=lambda: b)
    r = c.post("/api/positions/AAPL/close")
    assert r.status_code == 503 and "paper" in r.text
    assert b.cancelled == [] and b.calls == []


def test_pnl_endpoint(sf, api):
    b = FakeTrading()
    pid, o = submitted(sf, b)
    o.status, o.filled_qty, o.filled_avg_price, o.filled_at = "filled", "10", "100", T0
    o.legs = [leg(1, "limit", "filled", "102", T0 + timedelta(minutes=5)), leg(2, "stop", "canceled")]
    executor(sf, b).sync()
    open_pid = new(sf, symbol="MSFT", status="APPROVED")
    executor(sf, FakeTrading()).submit(open_pid)
    c = api(trading_client_factory=lambda: FakeAccountBroker())
    j = c.get("/api/pnl").json()
    assert j["journal"]["realized_pl_today"] == 20.0
    assert [t["proposal_id"] for t in j["journal"]["closed_today"]] == [pid]
    assert j["journal"]["closed_today"][0]["exit_reason"] == "target"
    assert [t["symbol"] for t in j["journal"]["open"]] == ["MSFT"]
    assert j["broker"] == {"equity": 100250.0, "day_pl": 250.0, "unrealized_pl": 40.0, "unrealized_intraday_pl": 30.0,
                           "realized_pl_today": 220.0, "open_positions": 1}  # fmt: skip


def test_pnl_without_broker(sf, api):
    def no_keys():
        raise RuntimeError("ALPACA_API_KEY is not set.")

    j = api(trading_client_factory=no_keys).get("/api/pnl").json()
    assert j["broker"] is None and "not configured" in j["broker_error"] and j["journal"]["realized_pl_today"] == 0


def test_serve_factory_wires_revalidation_and_execution(monkeypatch):
    from daytrader import config
    from daytrader.execution import server

    for enabled in (True, False):
        s = Settings(_env_file=None, database_url="sqlite://", execution_enabled=enabled)
        monkeypatch.setattr(server, "get_settings", lambda s=s: s)
        monkeypatch.setattr(config, "get_settings", lambda s=s: s)
        app = server.create_server_app()
        assert isinstance(app.state.revalidator, Revalidator)
        if enabled:
            assert app.state.on_approved.__self__.__class__ is PaperExecutor
        else:
            assert app.state.on_approved is None
