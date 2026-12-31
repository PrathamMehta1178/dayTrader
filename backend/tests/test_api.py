"""Dashboard API: REST, websocket push, DB-poll fallback, mocked broker. No network."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import update
from sqlalchemy.orm import sessionmaker

from daytrader import proposals as P
from alpaca.trading.enums import PositionSide

from daytrader.api import events
from daytrader.api.app import create_app
from daytrader.config import Settings
from daytrader.proposals.db import make_engine
from daytrader.proposals.models import Base, Proposal
from daytrader.risk import AccountState, RiskConfig, evaluate
from daytrader.strategies.base import Check, Setup

NY = "America/New_York"


def utcnow():
    return datetime.now(timezone.utc)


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


def new(sf, symbol="AAPL", side="long", ttl=5, now=None, features=None):
    now = now or utcnow()
    entry, stop, target = (100.0, 99.0, 102.0) if side == "long" else (100.0, 101.0, 98.0)
    setup = Setup(
        symbol, "orb", side, pd.Timestamp(now).tz_convert(NY), entry, stop, target,
        checks=[Check("breakout", np.bool_(True), np.float64(100.5), "> 100.2", "close above OR high")],
        features=features or {"rel_volume": np.float64(2.5), "rsi": 61.0},
    )  # fmt: skip
    dec = evaluate(setup, AccountState(equity=100_000.0, buying_power=400_000.0), now, 120, RiskConfig())
    with sf() as s:
        p = P.create_from_setup(setup, dec, ml={"score": 0.61, "model_version": "m1"}, ttl_minutes=ttl, now=now, session=s)
        s.commit()
        return p.id


class FakeBroker:
    def get_account(self):
        return SimpleNamespace(account_number="PA123", status="ACTIVE", currency="USD", equity="100000.5",
                               cash="50000", buying_power="200000", portfolio_value="100000.5",
                               last_equity="99000", daytrade_count=1, pattern_day_trader=False)  # fmt: skip

    def get_all_positions(self):
        return [SimpleNamespace(symbol="AAPL", side=PositionSide.LONG, qty="10",
                                avg_entry_price="100", current_price="101.5", market_value="1015",
                                unrealized_pl="15", unrealized_plpc="0.015")]  # fmt: skip

    def get_orders(self, filter=None):
        self.last_filter = filter
        leg = SimpleNamespace(id="leg1", symbol="AAPL", type="stop", stop_price="99", status="held")
        return [SimpleNamespace(id="o1", symbol="AAPL", side="buy", type="limit", order_class="bracket",
                                qty="10", filled_qty="0", limit_price="100", status="new",
                                submitted_at=datetime(2026, 12, 1, 15, tzinfo=timezone.utc), legs=[leg])]  # fmt: skip


def no_keys():
    raise RuntimeError("ALPACA_API_KEY is not set.")


@pytest.fixture
def make_client(sf):
    clients = []

    def _make(**kw):
        kw.setdefault("poll_interval", None)
        kw.setdefault("trading_client_factory", FakeBroker)
        app = create_app(Settings(_env_file=None), kw.pop("session_factory", sf), **kw)
        c = TestClient(app)
        c.__enter__()
        clients.append(c)
        return c

    yield _make
    for c in clients:
        c.__exit__(None, None, None)


@pytest.fixture
def client(make_client):
    return make_client()


# ---------------------------------------------------------------- REST


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    j = r.json()
    assert j["status"] == "ok" and j["paper_only"] is True and j["db"] == "ok"


def test_list_newest_first_and_filters(client, sf):
    t = utcnow()
    a = new(sf, "AAPL", now=t - timedelta(minutes=2))
    b = new(sf, "MSFT", now=t - timedelta(minutes=1))
    c = new(sf, "NVDA", now=t)
    with sf() as s:
        P.reject(b, "trader", "meh", session=s)
        s.commit()
    j = client.get("/api/proposals").json()
    assert [x["id"] for x in j["items"]] == [c, b, a] and j["count"] == 3
    row = j["items"][0]
    assert row["symbol"] == "NVDA" and row["reward_risk"] == 2.0 and row["risk_per_share"] == 1.0
    assert "trail" not in row and "audit" not in row
    assert [x["id"] for x in client.get("/api/proposals?status=REJECTED").json()["items"]] == [b]
    assert len(client.get("/api/proposals?status=proposed,rejected").json()["items"]) == 3
    assert [x["id"] for x in client.get("/api/proposals?limit=1").json()["items"]] == [c]
    today = pd.Timestamp(t).tz_convert(NY).date()
    assert client.get(f"/api/proposals?date={today}").json()["count"] == 3
    assert client.get(f"/api/proposals?date={today - timedelta(days=3)}").json()["count"] == 0


def test_list_handles_unknown_status(client, sf):
    pid = new(sf)
    with sf() as s:  # a status this API version has never heard of (e.g. SHADOW)
        s.execute(update(Proposal).where(Proposal.id == pid).values(status="SHADOW"))
        s.commit()
    assert client.get("/api/proposals?status=SHADOW").json()["items"][0]["id"] == pid
    assert client.get("/api/proposals?status=NOPE").json()["count"] == 0
    d = client.get(f"/api/proposals/{pid}").json()
    assert d["status"] == "SHADOW" and d["actions"] == []
    assert client.post(f"/api/proposals/{pid}/approve").status_code == 409


def test_detail_has_trail_and_audit(client, sf):
    pid = new(sf)
    d = client.get(f"/api/proposals/{pid}").json()
    assert d["trail"]["checks"][0]["name"] == "breakout"
    assert d["trail"]["features"]["rel_volume"] == 2.5
    assert d["trail"]["ml"]["score"] == 0.61 and d["ml_score"] == 0.61
    assert d["audit"][0]["from_status"] is None and d["audit"][0]["to_status"] == "PROPOSED"
    assert d["actions"] == ["approve", "reject"]
    assert client.get("/api/proposals/9999").status_code == 404


def test_approve_then_illegal(client, sf):
    pid = new(sf)
    r = client.post(f"/api/proposals/{pid}/approve", json={"note": "looks clean"})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["status"] == "APPROVED" and d["decided_at"] and d["actions"] == []
    assert d["audit"][-1]["to_status"] == "APPROVED" and d["audit"][-1]["actor"] == "trader"
    assert d["audit"][-1]["note"] == "looks clean"
    r2 = client.post(f"/api/proposals/{pid}/approve")
    assert r2.status_code == 409 and r2.json()["detail"]["error"] == "illegal_transition"
    assert client.post(f"/api/proposals/{pid}/reject").status_code == 409
    assert client.post("/api/proposals/9999/approve").status_code == 404


def test_reject_with_note(client, sf):
    pid = new(sf)
    d = client.post(f"/api/proposals/{pid}/reject", json={"note": "news pending"}).json()
    assert d["status"] == "REJECTED" and d["reject_reason"] == "news pending"
    pid2 = new(sf, "MSFT")
    assert client.post(f"/api/proposals/{pid2}/reject").json()["reject_reason"] == "no reason given"


def test_approve_after_expiry_is_409_and_persists_expired(client, sf):
    pid = new(sf, now=utcnow() - timedelta(minutes=10), ttl=5)
    assert client.get(f"/api/proposals/{pid}").json()["actions"] == ["reject"]
    r = client.post(f"/api/proposals/{pid}/approve")
    assert r.status_code == 409 and r.json()["detail"]["error"] == "expired"
    assert client.get(f"/api/proposals/{pid}").json()["status"] == "EXPIRED"


def test_on_approved_hook_called(make_client, sf):
    called = []
    c = make_client(on_approved=called.append)
    pid = new(sf)
    assert c.post(f"/api/proposals/{pid}/approve").status_code == 200
    assert called == [pid]
    c.post(f"/api/proposals/{new(sf, 'MSFT')}/reject")
    assert called == [pid]


# ---------------------------------------------------------------- bars


def fake_bars(symbol, start, end, feed="sip"):
    idx = pd.date_range(f"{start} 09:30", periods=30, freq="1min", tz=NY)
    close = np.linspace(100, 103, 30)
    return pd.DataFrame(
        {"open": close, "high": close + 0.5, "low": close - 0.5, "close": close, "volume": 1000.0}, index=idx
    )


def test_bars_with_levels(make_client, sf):
    created = pd.Timestamp("2026-12-01 10:00", tz=NY).tz_convert("UTC").to_pydatetime()
    c = make_client(bars_loader=fake_bars, clock=lambda: created + timedelta(minutes=5))
    pid = new(sf, now=created)
    j = c.get(f"/api/proposals/{pid}/bars").json()
    assert j["symbol"] == "AAPL" and j["session_date"] == "2026-12-01" and j["feed"] == "iex"
    assert len(j["bars"]) == 30  # all bars are before "now" (10:05 ET)
    b0 = j["bars"][0]
    assert b0["time"] == int(pd.Timestamp("2026-12-01 09:30", tz=NY).timestamp())
    assert b0["vwap"] == pytest.approx(100.0)
    lv = {x["name"]: x for x in j["levels"]}
    assert lv["entry"]["price"] == 100.0 and lv["stop"]["price"] == 99.0 and lv["target"]["price"] == 102.0
    assert lv["or_high"]["source"] == "computed" and lv["or_high"]["price"] == pytest.approx(fake_bars("", "2026-12-01", "")["high"][:15].max())
    assert j["proposal_time"] == int(created.timestamp())


def test_bars_cut_at_now_and_features_levels(make_client, sf):
    created = pd.Timestamp("2026-12-01 09:40", tz=NY).tz_convert("UTC").to_pydatetime()
    c = make_client(bars_loader=fake_bars, clock=lambda: created)
    pid = new(sf, now=created, features={"or_high": 101.0, "or_low": 99.5})
    j = c.get(f"/api/proposals/{pid}/bars").json()
    assert len(j["bars"]) == 11  # 09:30..09:40
    lv = {x["name"]: x for x in j["levels"]}
    assert lv["or_high"] == {"name": "or_high", "price": 101.0, "source": "features"}


def test_bars_loader_failure_is_503(make_client, sf):
    def boom(*a, **k):
        raise RuntimeError("no data keys")

    c = make_client(bars_loader=boom)
    assert c.get(f"/api/proposals/{new(sf)}/bars").status_code == 503


# ---------------------------------------------------------------- broker


def test_account_positions_orders(client):
    a = client.get("/api/account").json()
    assert a["equity"] == 100000.5 and a["paper"] is True and a["account_number"] == "PA123"
    p = client.get("/api/positions").json()
    assert p["count"] == 1 and p["items"][0]["side"] == "long" and p["items"][0]["unrealized_pl"] == 15.0
    o = client.get("/api/orders?status=all").json()
    assert o["items"][0]["order_class"] == "bracket" and o["items"][0]["limit_price"] == 100.0
    assert o["items"][0]["legs"][0]["stop_price"] == 99.0
    assert o["items"][0]["submitted_at"].startswith("2026-12-01T15:00")
    assert client.get("/api/orders?status=bogus").status_code == 422


def test_broker_missing_keys_is_503(make_client):
    c = make_client(trading_client_factory=no_keys)
    for path in ("/api/account", "/api/positions", "/api/orders"):
        r = c.get(path)
        assert r.status_code == 503 and "not configured" in r.json()["detail"]


def test_broker_call_error_is_502(make_client):
    class Down(FakeBroker):
        def get_account(self):
            raise ConnectionError("alpaca down")

    assert make_client(trading_client_factory=Down).get("/api/account").status_code == 502


def test_cors_allows_vite(client):
    r = client.options(
        "/api/proposals",
        headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "GET"},
    )
    assert r.headers.get("access-control-allow-origin") == "http://localhost:5173"


# ---------------------------------------------------------------- websocket


def test_ws_receives_published_event(client):
    with client.websocket_connect("/ws") as ws:
        assert ws.receive_json()["type"] == "hello"
        events.publish({"type": "proposal.created", "proposal": {"id": 1}})
        got = ws.receive_json()
        assert got["type"] == "proposal.created" and got["proposal"]["id"] == 1 and "at" in got
        ws.send_text("ping")
        assert ws.receive_json()["type"] == "pong"


def test_ws_gets_approve_update(client, sf):
    pid = new(sf)
    with client.websocket_connect("/ws") as ws:
        ws.receive_json()
        client.post(f"/api/proposals/{pid}/approve")
        got = ws.receive_json()
        assert got["type"] == "proposal.updated" and got["proposal"]["id"] == pid
        assert got["proposal"]["status"] == "APPROVED"


def test_publish_proposal_dedups(sf):
    pid = new(sf)
    with sf() as s:
        p = s.get(Proposal, pid)
        assert events.publish_proposal(p) is True
        assert events.publish_proposal(p) is False  # same change again
        assert events.publish_proposal(p, reason="rationale") is True
        assert events.proposal_event(p)["type"] == "proposal.created"


def test_db_poller_publishes_out_of_process_changes(client, sf):
    poller = client.app.state.poller
    poller.prime()
    pid = new(sf)  # written "by the engine", no in-process publish
    with client.websocket_connect("/ws") as ws:
        ws.receive_json()
        assert poller.tick() == 1
        got = ws.receive_json()
        assert got["type"] == "proposal.created" and got["proposal"]["id"] == pid
        with sf() as s:
            P.reject(pid, "trader", "x", session=s)
            s.commit()
        assert poller.tick() == 1
        assert ws.receive_json()["proposal"]["status"] == "REJECTED"
        assert poller.tick() == 0


def test_db_poller_skips_already_published(client, sf):
    poller = client.app.state.poller
    poller.prime()
    pid = new(sf)
    with sf() as s:
        events.publish_proposal(s.get(Proposal, pid))  # engine published in-process too
    assert poller.tick() == 0


def test_db_poller_expires_stale(client, sf):
    poller = client.app.state.poller
    poller.prime()
    pid = new(sf, now=utcnow() - timedelta(minutes=10), ttl=5)
    poller.tick()
    with sf() as s:
        assert s.get(Proposal, pid).status == "EXPIRED"


def test_poll_loop_runs_in_background(make_client, tmp_path):
    import time

    # a file, as in the real app: with one shared in-memory connection, the poller's thread can
    # roll back the insert below half way through
    engine = make_engine(f"sqlite:///{(tmp_path / 'poll.db').as_posix()}")
    Base.metadata.create_all(engine)
    sf = sessionmaker(engine, expire_on_commit=False)
    c = make_client(poll_interval=0.05, session_factory=sf)
    with c.websocket_connect("/ws") as ws:
        ws.receive_json()
        pid = new(sf)
        deadline = time.time() + 5
        got = ws.receive_json()
        assert time.time() < deadline and got["proposal"]["id"] == pid


def test_trading_client_still_only_in_broker():
    from pathlib import Path
    import re

    api = Path(__file__).resolve().parents[1] / "daytrader" / "api"
    for f in api.glob("*.py"):
        assert not re.search(r"TradingClient\s*\(", f.read_text(encoding="utf-8")), f
