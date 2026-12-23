"""End-of-day flatten (#33), broker reconciliation (#32) and the approval cutoff. Every broker
is a fake: no network, no orders (paper or otherwise)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from daytrader import proposals as P
from daytrader.api import events
from daytrader.api.app import create_app
from daytrader.broker import PAPER_BASE_URL
from daytrader.config import Settings
from daytrader.execution.alpaca import PaperExecutor, client_order_id, eod_client_order_id, owner_of
from daytrader.execution.eod import Flattener, signed_positions
from daytrader.execution.reconcile import Reconciler
from daytrader.execution.revalidate import Revalidator
from daytrader.proposals.db import make_engine
from daytrader.proposals.models import Base
from daytrader.risk import AccountState, RiskConfig, evaluate
from daytrader.strategies.base import Setup

NY = ZoneInfo("America/New_York")
LIVE_URL = "https://api.alpaca.markets"


def et(day: str, hhmm: str) -> datetime:
    return datetime.fromisoformat(f"{day}T{hhmm}:00").replace(tzinfo=NY).astimezone(timezone.utc)


DAY = "2026-12-22"  # a regular session, 16:00 close
HALF = "2026-11-27"  # day after Thanksgiving, 13:00 close
OPENED = et(DAY, "10:00")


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


class Clock:
    def __init__(self, t):
        self.t = t

    def __call__(self):
        return self.t


class FakeBroker:
    """A small stateful paper broker. Records every write; `_base_url` is what
    assert_paper_client inspects. Cancels and market orders settle at once unless told not to."""

    def __init__(self, close_at=None, is_open=True):
        self._base_url = PAPER_BASE_URL
        self.orders: dict[str, SimpleNamespace] = {}
        self.positions: dict[str, float] = {}
        self.submitted, self.cancelled = [], []
        self.close_at = close_at or et(DAY, "16:00")
        self.is_open = is_open
        self.instant_cancel = True
        self.fill_market = True
        self.reject_market = None
        self.prices = {"AAPL": 101.0, "MSFT": 300.0}
        self.flip_to_live_on_clock = False
        self.missing = set()

    # reads
    def get_clock(self):
        if self.flip_to_live_on_clock:
            self._base_url = LIVE_URL
        return SimpleNamespace(is_open=self.is_open, next_close=self.close_at, next_open=self.close_at + timedelta(hours=17))

    def get_all_positions(self):
        return [SimpleNamespace(symbol=s, qty=str(abs(q)), side="long" if q > 0 else "short") for s, q in self.positions.items() if q]

    def get_order_by_id(self, oid, filter=None):
        if oid in self.missing or oid not in self.orders:
            raise RuntimeError('{"code":40410000,"message":"order not found"}')
        return self.orders[oid]

    def get_order_by_client_id(self, coid):
        for o in self.orders.values():
            if o.client_order_id == coid:
                return o
        raise RuntimeError("order not found")

    def get_orders(self, filter=None):
        working = {"new", "accepted", "held", "pending_new", "partially_filled", "pending_cancel"}
        out = []
        for o in self.orders.values():
            is_open = o.status in working or any(leg.status in working for leg in o.legs)
            if str(getattr(filter.status, "value", filter.status)) == "open" and is_open:
                out.append(o)
        return out

    # writes
    def _all(self):
        for o in self.orders.values():
            yield o
            yield from o.legs

    def cancel_order_by_id(self, oid):
        self.cancelled.append(oid)
        for o in self._all():
            if str(o.id) == oid:
                o.status = "canceled" if self.instant_cancel else "pending_cancel"

    def submit_order(self, req):
        self.submitted.append(req)
        if self.reject_market and req.type.value == "market":
            raise RuntimeError(self.reject_market)
        oid = f"ord-{len(self.submitted)}"
        o = SimpleNamespace(
            id=oid, client_order_id=req.client_order_id, symbol=req.symbol, side=req.side.value,
            type=req.type.value, status="accepted", qty=str(req.qty), filled_qty="0", filled_avg_price=None,
            filled_at=None, legs=[],
        )  # fmt: skip
        self.orders[oid] = o
        if req.type.value == "market" and self.fill_market:
            self.fill(o, self.prices[req.symbol])
        return o

    # test helpers
    def fill(self, o, price, at=None):
        o.status, o.filled_qty, o.filled_avg_price, o.filled_at = "filled", o.qty, str(price), at or OPENED
        sign = 1 if o.side == "buy" else -1
        self.positions[o.symbol] = self.positions.get(o.symbol, 0.0) + sign * float(o.qty)

    def fill_entry(self, oid, price=100.0):
        """Entry of a bracket fills: the stop and target legs go live."""
        o = self.orders[oid]
        self.fill(o, price)
        exit_side = "sell" if o.side == "buy" else "buy"
        o.legs = [
            SimpleNamespace(id=f"{oid}-tp", client_order_id=f"x-{oid}-tp", symbol=o.symbol, side=exit_side, type="limit",
                            status="new", qty=o.qty, filled_avg_price=None, filled_at=None, legs=[]),
            SimpleNamespace(id=f"{oid}-sl", client_order_id=f"x-{oid}-sl", symbol=o.symbol, side=exit_side, type="stop",
                            status="held", qty=o.qty, filled_avg_price=None, filled_at=None, legs=[]),
        ]  # fmt: skip
        return o

    def foreign(self, oid, symbol="MSFT", status="new"):
        o = SimpleNamespace(id=oid, client_order_id=f"manual-{oid}", symbol=symbol, side="buy", type="limit",
                            status=status, qty="5", filled_qty="0", filled_avg_price=None, filled_at=None, legs=[])  # fmt: skip
        self.orders[oid] = o
        return o


def new(sf, symbol="AAPL", side="long", now=OPENED):
    entry, stop, target = (100.0, 99.0, 102.0) if side == "long" else (100.0, 101.0, 98.0)
    setup = Setup(symbol, "orb", side, pd.Timestamp(now).tz_convert("America/New_York"), entry, stop, target)
    dec = evaluate(setup, AccountState(equity=10_000.0, buying_power=40_000.0), now, 120, RiskConfig())
    with sf() as s:
        p = P.create_from_setup(setup, dec, ttl_minutes=30, now=now, session=s)
        s.commit()
        return p.id


def approve(sf, pid, now=OPENED):
    with sf() as s:
        P.approve(pid, "trader", now=now, session=s)
        s.commit()


def get(sf, pid):
    with sf() as s:
        return P.get(pid, session=s)


def make(sf, broker, now, **kw):
    clock = Clock(now)
    ex = PaperExecutor(sf, lambda: broker, clock=clock)
    alerts = []
    kw.setdefault("alert", lambda key, subject, lines: alerts.append((key, subject, lines)))
    fl = Flattener(sf, ex, clock=clock, **kw)
    return ex, fl, clock, alerts


def open_trade(sf, broker, ex, symbol="AAPL", side="long", fill=100.0):
    pid = new(sf, symbol, side)
    approve(sf, pid)
    oid = ex.submit(pid)
    broker.fill_entry(oid, fill)
    ex.sync()
    assert get(sf, pid).status == "FILLED"
    return pid, oid


# ---------------------------------------------------------------- flatten timing


def test_waits_until_the_flatten_time(sf):
    b = FakeBroker()
    ex, fl, clock, _ = make(sf, b, et(DAY, "15:54"))
    pid, _ = open_trade(sf, b, ex)
    st = fl.tick()
    assert st["state"] == "waiting" and b.cancelled == [] and len(b.submitted) == 1
    assert st["flatten_at"] == et(DAY, "15:55").isoformat() and st["cutoff_at"] == et(DAY, "15:50").isoformat()
    assert st["close_at"] == et(DAY, "16:00").isoformat() and st["market_open"] is True
    assert get(sf, pid).status == "FILLED"


def test_flattens_a_filled_trade_at_1555(sf):
    b = FakeBroker()
    ex, fl, clock, alerts = make(sf, b, et(DAY, "15:55"))
    pid, oid = open_trade(sf, b, ex)
    st = fl.tick()
    assert sorted(b.cancelled) == sorted([f"{oid}-tp", f"{oid}-sl"])
    exit_req = b.submitted[-1]
    p = get(sf, pid)
    assert exit_req.type.value == "market" and exit_req.side.value == "sell" and exit_req.qty == p.order.filled_qty
    assert exit_req.time_in_force.value == "day" and exit_req.client_order_id == eod_client_order_id(p)
    assert p.status == "CLOSED" and p.order.exit_reason == "eod_flatten"
    assert p.order.realized_pnl == pytest.approx((101.0 - 100.0) * p.order.filled_qty)
    assert st["state"] == "flat" and st["remaining"] == [] and alerts == []
    assert b.positions["AAPL"] == 0
    notes = [e.note for e in p.events if e.note and e.note.startswith("eod_flatten")]
    assert any("market exit" in n for n in notes)
    assert {a["action"] for a in st["actions"]} >= {"cancel_order", "exit_sent"}


def test_short_is_covered_with_a_buy(sf):
    b = FakeBroker()
    ex, fl, clock, _ = make(sf, b, et(DAY, "15:56"))
    pid, _ = open_trade(sf, b, ex, side="short")
    fl.tick()
    assert b.submitted[-1].side.value == "buy"
    p = get(sf, pid)
    assert p.status == "CLOSED" and p.order.realized_pnl == pytest.approx((100.0 - 101.0) * p.order.filled_qty)


def test_half_day_uses_the_early_close(sf):
    b = FakeBroker(close_at=et(HALF, "13:00"))
    ex, fl, clock, _ = make(sf, b, et(HALF, "12:54"))
    pid, _ = open_trade(sf, b, ex)
    assert fl.tick()["state"] == "waiting"
    assert fl.status["flatten_at"] == et(HALF, "12:55").isoformat()
    clock.t = et(HALF, "12:55")
    fl.tick()
    assert get(sf, pid).status == "CLOSED"


def test_late_start_flattens_immediately_while_open(sf):
    b = FakeBroker()
    ex, _, _, _ = make(sf, b, et(DAY, "15:00"))
    pid, _ = open_trade(sf, b, ex)
    # the server was down at 15:55 and comes back at 15:58
    _, late, _, _ = make(sf, b, et(DAY, "15:58"))
    assert late.tick()["state"] == "flat"
    assert get(sf, pid).order.exit_reason == "eod_flatten"


def test_nothing_happens_when_the_market_is_closed(sf):
    b = FakeBroker()
    ex, fl, clock, _ = make(sf, b, et(DAY, "15:00"))
    pid, _ = open_trade(sf, b, ex)
    b.is_open = False
    b.close_at = et("2026-12-23", "16:00")
    clock.t = et(DAY, "16:30")
    st = fl.tick()
    assert st["state"] == "closed" and b.cancelled == [] and len(b.submitted) == 1
    assert st["flatten_at"] == et("2026-12-23", "15:55").isoformat()  # the next session's


def test_disabled_does_nothing(sf):
    b = FakeBroker()
    ex, fl, _, _ = make(sf, b, et(DAY, "15:57"), enabled=False)
    open_trade(sf, b, ex)
    assert fl.tick()["state"] == "disabled" and b.cancelled == []


# ---------------------------------------------------------------- idempotency / restart


def test_idempotent_across_ticks_and_restarts(sf):
    b = FakeBroker()
    b.instant_cancel = False  # legs sit in pending_cancel for a while
    ex, fl, clock, _ = make(sf, b, et(DAY, "15:55"))
    pid, oid = open_trade(sf, b, ex)
    fl.tick()
    fl.tick()
    assert len(b.submitted) == 1  # no exit while the legs still hold the shares
    assert sorted(b.cancelled) == sorted([f"{oid}-tp", f"{oid}-sl"])  # each leg cancelled once
    for leg in b.orders[oid].legs:
        leg.status = "canceled"
    b.fill_market = False
    fl.tick()
    assert len(b.submitted) == 2 and get(sf, pid).status == "FILLED"  # exit working
    # restart: a new flattener finds the exit by client_order_id instead of sending another
    _, again, _, _ = make(sf, b, et(DAY, "15:56"))
    again.tick()
    assert len(b.submitted) == 2
    b.fill(b.orders["ord-2"], 100.5)
    again.tick()
    p = get(sf, pid)
    assert p.status == "CLOSED" and p.order.exit_reason == "eod_flatten" and p.order.realized_pnl == pytest.approx(0.5 * p.order.filled_qty)
    again.tick()
    assert len(b.submitted) == 2


def test_order_sync_records_the_flatten_exit_as_eod(sf):
    """If the 5 s order sync sees the filled exit first, the reason is still eod_flatten."""
    b = FakeBroker()
    ex, fl, clock, _ = make(sf, b, et(DAY, "15:55"))
    pid, oid = open_trade(sf, b, ex)
    b.fill_market = False
    fl.tick()
    b.fill(b.orders["ord-2"], 101.0)
    ex.sync()
    assert get(sf, pid).order.exit_reason == "eod_flatten"


def test_target_filled_meanwhile_is_left_to_the_order_sync(sf):
    b = FakeBroker()
    ex, fl, clock, _ = make(sf, b, et(DAY, "15:55"))
    pid, oid = open_trade(sf, b, ex)
    tp, sl = b.orders[oid].legs
    tp.status, tp.filled_avg_price, tp.filled_at = "filled", "102", et(DAY, "15:54")
    sl.status = "canceled"
    fl.tick()
    assert len(b.submitted) == 1  # no flatten exit
    ex.sync()
    assert get(sf, pid).order.exit_reason == "target"


# ---------------------------------------------------------------- entries / approvals


def test_cancels_unfilled_entries_and_pending_approvals(sf):
    b = FakeBroker()
    ex, fl, clock, _ = make(sf, b, et(DAY, "15:55"))
    working = new(sf, "AAPL")
    approve(sf, working)
    oid = ex.submit(working)
    waiting = new(sf, "MSFT")
    approve(sf, waiting)  # approved, the order not sent yet
    fl.tick()
    assert b.cancelled == [oid]
    assert get(sf, waiting).status == "CANCELLED" and "eod_flatten" in get(sf, waiting).events[-1].note
    ex.sync()  # the broker reports the entry cancelled
    assert get(sf, working).status == "CANCELLED"
    assert fl.tick()["state"] == "flat"


def test_partial_fill_is_cancelled_then_closed(sf):
    b = FakeBroker()
    ex, fl, clock, _ = make(sf, b, et(DAY, "15:55"))
    pid = new(sf)
    approve(sf, pid)
    oid = ex.submit(pid)
    o = b.orders[oid]
    o.status, o.filled_qty, o.filled_avg_price, o.filled_at = "partially_filled", "3", "100", OPENED
    b.positions["AAPL"] = 3
    fl.tick()
    assert b.cancelled == [oid]
    ex.sync()  # canceled with 3 filled -> FILLED (3)
    assert get(sf, pid).status == "FILLED" and get(sf, pid).order.filled_qty == 3
    fl.tick()
    assert b.submitted[-1].qty == 3 and get(sf, pid).status == "CLOSED"


# ---------------------------------------------------------------- only ours


def test_only_touches_what_daytrader_created(sf):
    b = FakeBroker()
    ex, fl, clock, _ = make(sf, b, et(DAY, "15:55"))
    pid, _ = open_trade(sf, b, ex)
    b.positions["AAPL"] += 5  # the trader bought 5 more by hand
    b.positions["MSFT"] = 20  # and holds MSFT
    b.foreign("manual-1")
    st = fl.tick()
    assert "manual-1" not in b.cancelled
    exit_req = b.submitted[-1]
    assert exit_req.symbol == "AAPL" and exit_req.qty == get(sf, pid).order.filled_qty
    assert all(r.symbol == "AAPL" for r in b.submitted)
    assert b.positions["AAPL"] == 5 and b.positions["MSFT"] == 20
    alone = {(x["kind"], x["symbol"]) for x in st["left_alone"]}
    assert alone == {("order", "MSFT"), ("position", "MSFT"), ("position", "AAPL")}


def test_a_recreated_database_cannot_claim_old_orders(sf):
    b = FakeBroker()
    pid = new(sf)
    p = get(sf, pid)
    other = SimpleNamespace(id="zzz", client_order_id=f"dt-{pid}-19990101000000")
    mine = SimpleNamespace(id="yyy", client_order_id=client_order_id(p))
    with sf() as s:
        assert owner_of(s, other) is None
        assert owner_of(s, mine).id == pid
    assert b.cancelled == []


def test_signed_positions():
    pos = [SimpleNamespace(symbol="aapl", qty="10", side="long"), SimpleNamespace(symbol="TSLA", qty="-4", side="short"),
           SimpleNamespace(symbol="NVDA", qty="3", side="short")]  # fmt: skip
    assert signed_positions(pos) == {"AAPL": 10.0, "TSLA": -4.0, "NVDA": -3.0}


# ---------------------------------------------------------------- failures and alerts


def test_refused_exit_alerts_and_not_flat_alert_once(sf):
    b = FakeBroker()
    b.reject_market = "insufficient buying power"
    ex, fl, clock, alerts = make(sf, b, et(DAY, "15:55"))
    pid, _ = open_trade(sf, b, ex)
    st = fl.tick()
    assert get(sf, pid).status == "FILLED" and st["state"] == "flattening"
    assert st["errors"] and "insufficient buying power" in st["errors"][0]["message"]
    assert [a[0] for a in alerts] == [f"eod:{DAY}:error:{pid}"]
    fl.tick()  # retried, refused again: no second alert, no second error entry
    assert len(alerts) == 1 and len(fl.status["errors"]) == 1
    clock.t = et(DAY, "15:59")
    fl.tick()
    fl.tick()
    assert [a[0] for a in alerts] == [f"eod:{DAY}:error:{pid}", f"eod:{DAY}:not_flat"]
    assert "AAPL" in alerts[1][2][0]


def test_missing_broker_position_is_an_error_not_an_order(sf):
    b = FakeBroker()
    ex, fl, clock, alerts = make(sf, b, et(DAY, "15:55"))
    pid, _ = open_trade(sf, b, ex)
    b.positions["AAPL"] = 0  # closed by hand in the Alpaca dashboard
    fl.tick()
    assert len(b.submitted) == 1 and alerts and "no long AAPL position" in alerts[0][2][0]


def test_paper_guard_before_every_flatten_write(sf):
    b = FakeBroker()
    ex, fl, clock, _ = make(sf, b, et(DAY, "15:55"))
    pid, _ = open_trade(sf, b, ex)
    approve(sf, new(sf, "MSFT"))
    b.flip_to_live_on_clock = True  # the client stops being a paper client mid-tick
    st = fl.tick()
    assert b.cancelled == [] and len(b.submitted) == 1
    assert get(sf, pid).status == "FILLED" and st["error"] and "paper" in st["error"]


def test_refuses_a_non_paper_client_outright(sf):
    b = FakeBroker()
    b._base_url = LIVE_URL
    _, fl, _, _ = make(sf, b, et(DAY, "15:57"))
    st = fl.tick()
    assert st["state"] == "unknown" and "paper" in st["error"] and b.cancelled == [] and b.submitted == []


# ---------------------------------------------------------------- reconciliation


def recon(sf, broker, now, **kw):
    clock = Clock(now)
    ex = PaperExecutor(sf, lambda: broker, clock=clock)
    alerts = []
    r = Reconciler(sf, ex, clock=clock, alert=lambda *a: alerts.append(a), **kw)
    return ex, r, clock, alerts


def codes(report):
    return sorted(w["code"] for w in report["warnings"])


def test_runs_at_startup_then_on_its_interval(sf):
    b = FakeBroker()
    _, r, clock, _ = recon(sf, b, OPENED, interval_seconds=60)
    assert r.maybe_run() is not None
    assert r.maybe_run() is None
    clock.t += timedelta(seconds=61)
    assert r.maybe_run() is not None


def test_clean_account_is_ok(sf):
    b = FakeBroker()
    ex, r, _, _ = recon(sf, b, OPENED)
    open_trade(sf, b, ex)
    rep = r.run()
    assert rep["ok"] and rep["warnings"] == [] and rep["positions"] == 1


def test_reports_foreign_positions_and_orders_without_touching_them(sf):
    b = FakeBroker()
    _, r, _, _ = recon(sf, b, OPENED)
    b.positions["MSFT"] = 20
    b.foreign("manual-1")
    rep = r.run()
    assert codes(rep) == ["foreign_order", "unknown_position"] and rep["ok"]  # info only
    assert b.cancelled == [] and b.submitted == []


def test_extra_shares_are_reported(sf):
    b = FakeBroker()
    ex, r, _, _ = recon(sf, b, OPENED)
    open_trade(sf, b, ex)
    b.positions["AAPL"] += 5
    assert codes(r.run()) == ["extra_shares"]


def test_fixes_a_fill_the_order_sync_missed(sf):
    b = FakeBroker()
    ex, r, _, _ = recon(sf, b, OPENED)
    pid = new(sf)
    approve(sf, pid)
    oid = ex.submit(pid)
    b.fill_entry(oid)  # filled while the server was down
    rep = r.run()
    assert get(sf, pid).status == "FILLED"
    assert rep["fixes"] == [{"proposal_id": pid, "symbol": "AAPL", "fix": "SUBMITTED -> FILLED from the broker order"}]
    assert rep["ok"]


def test_approved_with_order_at_broker_becomes_submitted(sf):
    """Crash between sending the order and recording it: found by client_order_id."""
    b = FakeBroker()
    ex, r, clock, _ = recon(sf, b, OPENED + timedelta(minutes=5))
    pid = new(sf)
    approve(sf, pid)
    b.submit_order(ex.build_request(get(sf, pid)))
    rep = r.run()
    p = get(sf, pid)
    assert p.status == "SUBMITTED" and p.order.broker_order_id == "ord-1"
    assert "APPROVED -> SUBMITTED" in rep["fixes"][0]["fix"]


def test_approved_never_sent_is_warned_once_in_the_audit_log(sf):
    b = FakeBroker()
    _, r, clock, _ = recon(sf, b, OPENED + timedelta(minutes=5))
    pid = new(sf)
    approve(sf, pid)
    assert codes(r.run()) == ["approved_not_sent"]
    assert codes(r.run()) == ["approved_not_sent"]
    notes = [e.note for e in get(sf, pid).events if e.note and e.note.startswith("reconcile warning")]
    assert len(notes) == 1 and get(sf, pid).status == "APPROVED"
    # also once across a restart
    _, r2, _, _ = recon(sf, b, OPENED + timedelta(minutes=6))
    r2.run()
    assert len([e for e in get(sf, pid).events if e.note and e.note.startswith("reconcile warning")]) == 1


def test_recently_approved_is_given_time(sf):
    b = FakeBroker()
    _, r, _, _ = recon(sf, b, OPENED + timedelta(seconds=30))
    approve(sf, new(sf))
    assert r.run()["warnings"] == []


def test_filled_without_a_broker_position(sf):
    b = FakeBroker()
    ex, r, _, _ = recon(sf, b, OPENED)
    pid, _ = open_trade(sf, b, ex)
    b.positions["AAPL"] = 0
    rep = r.run()
    assert codes(rep) == ["position_short_fall"] and not rep["ok"]
    assert get(sf, pid).status == "FILLED"  # ambiguous: reported, not changed
    assert any("reconcile warning" in (e.note or "") for e in get(sf, pid).events)


def test_order_missing_at_the_broker(sf):
    b = FakeBroker()
    ex, r, _, _ = recon(sf, b, OPENED)
    pid = new(sf)
    approve(sf, pid)
    oid = ex.submit(pid)
    b.missing.add(oid)
    rep = r.run()
    assert "order_missing" in codes(rep) and get(sf, pid).status == "SUBMITTED"


def test_cancels_stray_orders_of_finished_proposals(sf):
    b = FakeBroker()
    ex, r, _, _ = recon(sf, b, OPENED)
    pid = new(sf)
    approve(sf, pid)
    oid = ex.submit(pid)
    with sf() as s:  # recorded CANCELLED while the order kept working at the broker
        P.cancel(pid, "system", "test", now=OPENED, session=s)
        s.commit()
    rep = r.run()
    assert b.cancelled == [oid] and "stray order" in rep["fixes"][0]["fix"]
    assert any("reconcile: cancelled stray" in (e.note or "") for e in get(sf, pid).events)


def test_stray_cancel_checks_the_paper_guard(sf):
    b = FakeBroker()
    ex, r, _, _ = recon(sf, b, OPENED)
    pid = new(sf)
    approve(sf, pid)
    ex.submit(pid)
    with sf() as s:
        P.cancel(pid, "system", "test", now=OPENED, session=s)
        s.commit()
    b.flip_to_live_on_clock = True
    rep = r.run()
    assert b.cancelled == [] and "broker_unreachable" in codes(rep)


def test_held_overnight_alerts_once(sf):
    b = FakeBroker()
    ex, r, clock, alerts = recon(sf, b, OPENED)
    pid, _ = open_trade(sf, b, ex)
    b.is_open = False
    clock.t = et(DAY, "16:30")
    rep = r.run()
    assert "held_overnight" in codes(rep) and not rep["ok"] and rep["market_open"] is False
    r.run()
    assert len(alerts) == 1 and f"#{pid} AAPL FILLED" in alerts[0][2]


def test_broker_unreachable_is_a_warning(sf):
    def no_keys():
        raise RuntimeError("ALPACA_API_KEY is not set.")

    r = Reconciler(sf, PaperExecutor(sf, no_keys), clock=lambda: OPENED)
    rep = r.run()
    assert codes(rep) == ["broker_unreachable"] and not rep["ok"]


# ---------------------------------------------------------------- approval cutoff (revalidation)


def reval(mtc):
    def minutes_to_close(now):
        if isinstance(mtc, Exception):
            raise mtc
        return mtc

    def account(pending):
        return AccountState(equity=100_000.0, buying_power=400_000.0, pending_proposal_symbols=list(pending))

    return Revalidator(price=lambda s: (100.05, OPENED), account=account, minutes_to_close=minutes_to_close,
                       risk_config=RiskConfig(no_entry_minutes_before_close=0), approval_cutoff_minutes=10)  # fmt: skip


def test_approval_cutoff(sf):
    p = get(sf, new(sf))
    assert reval(11.0)(p, OPENED, []).ok
    rv = reval(9.5)(p, OPENED, [])
    assert rv.outcome == "expire" and "approval_cutoff" in rv.message() and "end-of-day flatten" in rv.message()
    rv = reval(None)(p, OPENED, [])
    assert rv.outcome == "expire" and "market is closed" in rv.message()
    rv = reval(RuntimeError("calendar down"))(p, OPENED, [])
    assert rv.outcome == "refuse" and "calendar down" in rv.message()


def test_cutoff_comes_from_settings():
    s = Settings(_env_file=None, eod_approval_cutoff_minutes_before_close=12)
    rv = Revalidator.from_settings(s, market_status=lambda sym: None)
    assert rv.approval_cutoff_minutes == 12


# ---------------------------------------------------------------- API + wiring


def test_broker_health_endpoint(sf):
    app = create_app(Settings(_env_file=None), sf, poll_interval=None)
    with TestClient(app) as c:
        j = c.get("/api/health/broker").json()
        assert j["monitoring"] is False and j["ok"] and j["warnings"] == [] and j["paper_only"]
        b = FakeBroker()
        ex, fl, _, _ = make(sf, b, et(DAY, "15:00"))
        _, r, _, _ = recon(sf, b, et(DAY, "15:00"))
        b.positions["MSFT"] = 20
        b.positions["AAPL"] = 0
        pid, _ = open_trade(sf, b, ex)
        b.positions["AAPL"] = 0
        fl.tick()
        r.run()
        app.state.flattener, app.state.reconciler = fl, r
        j = c.get("/api/health/broker").json()
        assert j["monitoring"] and not j["ok"]
        assert {w["code"] for w in j["warnings"]} == {"unknown_position", "position_short_fall"}
        assert j["flatten"]["state"] == "waiting" and j["flatten"]["flatten_at"] == et(DAY, "15:55").isoformat()


def test_serve_wires_the_monitors(monkeypatch):
    from daytrader import config
    from daytrader.execution import server

    s = Settings(_env_file=None, database_url="sqlite://", execution_enabled=True, notify_enabled=False)
    monkeypatch.setattr(server, "get_settings", lambda: s)
    monkeypatch.setattr(config, "get_settings", lambda: s)
    app = server.create_server_app()
    assert isinstance(app.state.flattener, Flattener) and isinstance(app.state.reconciler, Reconciler)
    assert app.state.flattener.minutes == 5 and app.state.flattener.cutoff_minutes == 10
    assert app.state.flattener.alert_fn is None  # NOTIFY_ENABLED=false

    s2 = Settings(_env_file=None, database_url="sqlite://", execution_enabled=False)
    monkeypatch.setattr(server, "get_settings", lambda: s2)
    monkeypatch.setattr(config, "get_settings", lambda: s2)
    app = server.create_server_app()
    assert app.state.flattener is None and app.state.reconciler is None


def test_serve_alerts_go_through_the_notifier(sf, tmp_path):
    from daytrader.execution.server import make_alert

    s = Settings(_env_file=None, notify_enabled=True, outbox_dir=tmp_path / "outbox")
    alert = make_alert(s, sf)
    assert alert("eod:x", "test", ["line"]) == "outbox"
    assert alert("eod:x", "test", ["line"]) == "duplicate"
