import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from daytrader import proposals as P
from daytrader.proposals import IllegalTransition, ProposalExpired, ProposalNotFound, ProposalStatus as S
from daytrader.proposals.db import demo_rewrite
from daytrader.risk import AccountState, RiskConfig, evaluate
from daytrader.strategies.base import Check, Setup

T0 = datetime(2026, 12, 1, 15, 0, tzinfo=timezone.utc)


@pytest.fixture(autouse=True)
def db():
    engine = P.init_db("sqlite://")
    yield engine
    engine.dispose()


def make_setup(symbol="AAPL", side="long"):
    entry, stop, target = (100.0, 99.0, 102.0) if side == "long" else (100.0, 101.0, 98.0)
    return Setup(
        symbol,
        "orb",
        side,
        pd.Timestamp("2026-12-01 10:00", tz="America/New_York"),
        entry,
        stop,
        target,
        checks=[Check("breakout", np.bool_(True), np.float64(100.5), "> 100.2", "close above OR high")],
        features={"rel_volume": np.float64(2.5), "rsi": 61.0, "atr_pct": float("nan")},
    )


def decision(setup):
    acct = AccountState(equity=100_000.0, buying_power=400_000.0)
    return evaluate(setup, acct, T0, 120, RiskConfig())


def new(symbol="AAPL", side="long", ttl=5, ml=None, now=T0):
    s = make_setup(symbol, side)
    return P.create_from_setup(s, decision(s), ml=ml, ttl_minutes=ttl, now=now)


def statuses(pid):
    return [(e.from_status, e.to_status) for e in P.get(pid).events]


# ---------------------------------------------------------------- creation


def test_create_persists_trail_and_audit():
    ml = {"score": np.float64(0.63), "model_version": "lgbm-2026-12-01", "top_features": [("rsi", 0.1)]}
    p = new(ml=ml)
    assert p.id is not None
    got = P.get(p.id)
    assert got.status == S.PROPOSED
    assert got.shares == 250
    assert got.ml_score == pytest.approx(0.63)
    assert got.model_version == "lgbm-2026-12-01"
    assert got.expires_at == T0 + timedelta(minutes=5)
    assert got.created_at.tzinfo is not None
    assert got.rationale is None
    t = got.trail
    assert t["checks"][0]["name"] == "breakout" and t["checks"][0]["passed"] is True
    assert t["features"]["rel_volume"] == 2.5
    assert t["features"]["atr_pct"] is None  # NaN made JSON-safe
    assert t["risk"]["approved"] is True and t["risk"]["sizing"]["shares"] == 250
    assert t["ml"]["top_features"] == [["rsi", 0.1]]
    assert t["setup"]["symbol"] == "AAPL" and "checks" not in t["setup"]
    assert statuses(p.id) == [(None, "PROPOSED")]
    assert P.get(p.id).events[0].actor == "engine"


def test_create_without_ml():
    p = new()
    assert p.ml_score is None and p.model_version is None and p.trail["ml"] is None


def test_create_refuses_blocked_risk_decision():
    s = make_setup()
    blocked = evaluate(s, AccountState(equity=100_000.0, buying_power=400_000.0), T0, None, RiskConfig())
    assert not blocked.approved
    with pytest.raises(ValueError):
        P.create_from_setup(s, blocked, now=T0)


def test_set_rationale():
    p = new()
    P.set_rationale(p.id, "ORB with 2.5x volume.")
    d = P.get(p.id).to_dict()
    assert d["rationale"] == "ORB with 2.5x volume." and d["trail"]["rationale"] == d["rationale"]


# ---------------------------------------------------------------- legal transitions


def test_full_happy_path_long():
    p = new()
    P.approve(p.id, "trader", now=T0 + timedelta(minutes=1))
    P.mark_submitted(p.id, "abc-123", now=T0 + timedelta(minutes=1, seconds=2))
    P.mark_filled(p.id, 100.10, filled_at=T0 + timedelta(minutes=2))
    p = P.close(p.id, 102.0, "target", closed_at=T0 + timedelta(minutes=30))
    assert p.status == S.CLOSED
    o = P.get(p.id).order
    assert o.broker_order_id == "abc-123"
    assert o.filled_qty == 250 and o.filled_avg_price == 100.10
    assert o.realized_pnl == pytest.approx((102.0 - 100.10) * 250)
    assert o.exit_reason == "target" and o.status == "CLOSED"
    assert statuses(p.id) == [
        (None, "PROPOSED"),
        ("PROPOSED", "APPROVED"),
        ("APPROVED", "SUBMITTED"),
        ("SUBMITTED", "FILLED"),
        ("FILLED", "CLOSED"),
    ]
    assert [e.actor for e in P.get(p.id).events] == ["engine", "trader", "system", "broker", "broker"]
    assert P.get(p.id).decided_at == T0 + timedelta(minutes=1)


def test_short_pnl_and_explicit_pnl():
    p = new(side="short")
    P.approve(p.id, "trader", now=T0)
    P.mark_submitted(p.id, "s1", now=T0)
    P.mark_filled(p.id, 100.0, 10, filled_at=T0)
    P.close(p.id, 99.0, "target", closed_at=T0)
    assert P.get(p.id).order.realized_pnl == pytest.approx(10.0)

    q = new("MSFT")
    P.approve(q.id, "trader", now=T0)
    P.mark_submitted(q.id, "s2", now=T0)
    P.mark_filled(q.id, 100.0, filled_at=T0)
    P.close(q.id, 99.0, "stop", realized_pnl=-123.45, closed_at=T0)
    assert P.get(q.id).order.realized_pnl == -123.45


def test_reject():
    p = new()
    P.reject(p.id, "trader", "chasing", now=T0 + timedelta(seconds=30))
    got = P.get(p.id)
    assert got.status == S.REJECTED and got.reject_reason == "chasing"
    assert got.events[-1].note == "chasing" and got.events[-1].actor == "trader"
    assert got.decided_at == T0 + timedelta(seconds=30)


def test_cancel_from_approved_and_submitted():
    a = new("AAPL")
    P.approve(a.id, "trader", now=T0)
    P.cancel(a.id, "system", "price moved", now=T0)
    assert P.get(a.id).status == S.CANCELLED
    assert statuses(a.id)[-1] == ("APPROVED", "CANCELLED")

    b = new("MSFT")
    P.approve(b.id, "trader", now=T0)
    P.mark_submitted(b.id, "x", now=T0)
    P.cancel(b.id, "broker", "rejected by broker", now=T0)
    got = P.get(b.id)
    assert got.status == S.CANCELLED and got.order.status == "CANCELLED"
    assert statuses(b.id)[-1] == ("SUBMITTED", "CANCELLED")


# ---------------------------------------------------------------- illegal transitions


def _drive_to(status):
    if status == S.SHADOW:
        s = make_setup()
        p = P.create_shadow(s, "strategy_disabled", decision(s), now=T0)
        assert P.get(p.id).status == S.SHADOW
        return p.id
    p = new()
    path = {
        S.PROPOSED: [],
        S.APPROVED: ["approve"],
        S.REJECTED: ["reject"],
        S.EXPIRED: ["expire"],
        S.SUBMITTED: ["approve", "submit"],
        S.FILLED: ["approve", "submit", "fill"],
        S.CLOSED: ["approve", "submit", "fill", "close"],
        S.CANCELLED: ["approve", "cancel"],
    }[status]
    for step in path:
        _do(step, p.id)
    assert P.get(p.id).status == status
    return p.id


def _do(step, pid):
    return {
        "approve": lambda: P.approve(pid, "trader", now=T0),
        "reject": lambda: P.reject(pid, "trader", "no", now=T0),
        "expire": lambda: P.expire_stale(T0 + timedelta(hours=1)),
        "submit": lambda: P.mark_submitted(pid, "oid", now=T0),
        "fill": lambda: P.mark_filled(pid, 100.0, filled_at=T0),
        "close": lambda: P.close(pid, 101.0, "target", closed_at=T0),
        "cancel": lambda: P.cancel(pid, "system", now=T0),
    }[step]()


STEP_TARGET = {
    "approve": S.APPROVED,
    "reject": S.REJECTED,
    "submit": S.SUBMITTED,
    "fill": S.FILLED,
    "close": S.CLOSED,
    "cancel": S.CANCELLED,
}


@pytest.mark.parametrize("start", list(S))
@pytest.mark.parametrize("step", list(STEP_TARGET))
def test_transition_matrix(start, step):
    """Every (state, action) pair: legal ones succeed, illegal ones raise and change nothing."""
    pid = _drive_to(start)
    n_events = len(P.get(pid).events)
    if STEP_TARGET[step] in P.TRANSITIONS[start]:
        _do(step, pid)
        assert P.get(pid).status == STEP_TARGET[step]
        assert len(P.get(pid).events) == n_events + 1
    else:
        with pytest.raises(IllegalTransition):
            _do(step, pid)
        assert P.get(pid).status == start
        assert len(P.get(pid).events) == n_events


def test_terminal_states():
    assert P.TERMINAL == {S.REJECTED, S.EXPIRED, S.CLOSED, S.CANCELLED, S.SHADOW}
    assert P.can_transition("PROPOSED", "APPROVED")
    assert not P.can_transition("FILLED", "CANCELLED")


def test_illegal_transition_exception_fields():
    pid = _drive_to(S.REJECTED)
    with pytest.raises(IllegalTransition) as ei:
        P.approve(pid, "trader", now=T0)
    assert ei.value.from_status == S.REJECTED and ei.value.to_status == S.APPROVED


def test_not_found():
    with pytest.raises(ProposalNotFound):
        P.get(999)
    with pytest.raises(ProposalNotFound):
        P.approve(999, "trader")


# ---------------------------------------------------------------- approval safety and expiry


def test_double_approve_raises_and_records_once():
    p = new()
    P.approve(p.id, "trader", now=T0)
    with pytest.raises(IllegalTransition):
        P.approve(p.id, "trader", now=T0)
    assert statuses(p.id).count(("PROPOSED", "APPROVED")) == 1


def test_approve_with_stale_object_loses_race():
    """Simulate a concurrent approval: a second session read PROPOSED before the first
    committed. The conditional UPDATE must refuse it."""
    from daytrader.proposals.db import _Session

    p = new()
    s2 = _Session()
    stale = s2.get(P.Proposal, p.id)
    assert stale.status == S.PROPOSED
    P.approve(p.id, "trader-1", now=T0)  # committed by its own session
    with pytest.raises(IllegalTransition):
        P.approve(p.id, "trader-2", now=T0, session=s2)
    s2.rollback()
    s2.close()
    assert statuses(p.id).count(("PROPOSED", "APPROVED")) == 1
    assert P.get(p.id).events[-1].actor == "trader-1"


def test_approve_after_ttl_expires_instead():
    p = new(ttl=5)
    with pytest.raises(ProposalExpired):
        P.approve(p.id, "trader", now=T0 + timedelta(minutes=5))
    got = P.get(p.id)
    assert got.status == S.EXPIRED
    assert got.events[-1].actor == "system" and "trader" in got.events[-1].note
    with pytest.raises(IllegalTransition):
        P.approve(p.id, "trader", now=T0)


def test_approve_just_before_expiry_ok():
    p = new(ttl=5)
    assert P.approve(p.id, "trader", now=T0 + timedelta(minutes=4, seconds=59)).status == S.APPROVED


def test_expire_stale_only_touches_old_proposed():
    old = new("AAPL", now=T0)
    fresh = new("MSFT", now=T0 + timedelta(minutes=4))
    approved = new("NVDA", now=T0)
    P.approve(approved.id, "trader", now=T0)
    ids = P.expire_stale(T0 + timedelta(minutes=6))
    assert ids == [old.id]
    assert P.get(old.id).status == S.EXPIRED
    assert P.get(fresh.id).status == S.PROPOSED
    assert P.get(approved.id).status == S.APPROVED
    assert statuses(old.id)[-1] == ("PROPOSED", "EXPIRED")
    assert P.expire_stale(T0 + timedelta(minutes=6)) == []


# ---------------------------------------------------------------- queries


def test_list_pending_and_recent_and_active_symbols():
    a = new("AAPL", now=T0)
    b = new("MSFT", now=T0 + timedelta(minutes=1))
    c = new("NVDA", now=T0 + timedelta(minutes=2))
    P.reject(c.id, "trader", "no", now=T0)
    assert [p.id for p in P.list_pending()] == [a.id, b.id]
    assert [p.id for p in P.list_pending(now=T0 + timedelta(minutes=5, seconds=30))] == [b.id]
    assert [p.id for p in P.list_recent()] == [c.id, b.id, a.id]
    assert [p.id for p in P.list_recent(limit=1)] == [c.id]
    assert [p.id for p in P.list_recent(status="REJECTED")] == [c.id]
    assert P.active_symbols() == ["AAPL", "MSFT"]


# ---------------------------------------------------------------- serialization


def test_to_dict_json_round_trip():
    p = new(ml={"score": 0.7, "model_version": "v1", "shap": {"rsi": np.float32(0.12)}})
    P.set_rationale(p.id, "because")
    P.approve(p.id, "trader", now=T0 + timedelta(minutes=1))
    P.mark_submitted(p.id, "oid", now=T0 + timedelta(minutes=1))
    d = P.get(p.id).to_dict()
    assert json.loads(json.dumps(d)) == d
    assert d["status"] == "SUBMITTED"
    assert d["created_at"] == T0.isoformat()
    assert d["trail"]["ml"]["shap"]["rsi"] == pytest.approx(0.12)
    assert d["trail"]["risk"]["checks"][0].keys() == {"name", "passed", "value", "threshold", "detail"}
    assert [e["to_status"] for e in d["audit"]] == ["PROPOSED", "APPROVED", "SUBMITTED"]
    assert d["orders"][0]["broker_order_id"] == "oid"
    assert d["rationale"] == "because"


def test_file_db_persists(tmp_path):
    url = f"sqlite:///{(tmp_path / 't.db').as_posix()}"
    P.init_db(url)
    p = new()
    engine = P.init_db(url)  # reopen
    assert P.get(p.id).symbol == "AAPL"
    engine.dispose()


def test_default_database_url_points_at_backend():
    from daytrader.config import BACKEND, Settings

    url = Settings(_env_file=None).database_url
    assert url.startswith("sqlite:///") and url.endswith("daytrader.db")
    assert BACKEND.as_posix() in url


# ---------------------------------------------------------------- shadow


def test_shadow_is_recorded_with_reason_and_is_terminal():
    s = make_setup()
    p = P.create_shadow(s, "strategy_disabled: no demonstrated edge", decision(s), now=T0,
                        extra_trail={"gates": [{"name": "strategy", "passed": False}]})
    got = P.get(p.id)
    assert got.status == S.SHADOW
    assert got.shares == 250  # what sizing would have given
    assert got.trail["shadow_reason"].startswith("strategy_disabled")
    assert got.trail["gates"][0]["name"] == "strategy"
    assert got.to_dict()["shadow_reason"].startswith("strategy_disabled")
    assert statuses(p.id) == [(None, "SHADOW")]
    assert got.events[0].note.startswith("strategy_disabled")
    for fn in (lambda: P.approve(p.id, "trader", now=T0), lambda: P.reject(p.id, "trader", "x", now=T0)):
        with pytest.raises(IllegalTransition):
            fn()
    assert P.get(p.id).status == S.SHADOW


def test_shadow_without_risk_decision():
    p = P.create_shadow(make_setup(), "model_unavailable", None, now=T0)
    assert P.get(p.id).shares == 0 and P.get(p.id).trail["risk"] is None


def test_shadow_hidden_from_pending_active_recent_and_expiry():
    s = make_setup("TSLA")
    sh = P.create_shadow(s, "strategy_disabled", decision(s), now=T0)
    a = new("AAPL", now=T0)
    assert [p.id for p in P.list_pending()] == [a.id]
    assert P.active_symbols() == ["AAPL"]
    assert [p.id for p in P.list_recent()] == [a.id]
    assert [p.id for p in P.list_recent(include_shadow=True)] == [a.id, sh.id]  # same time, newer id first
    assert [p.id for p in P.list_recent(status="SHADOW")] == [sh.id]
    assert P.expire_stale(T0 + timedelta(hours=1)) == [a.id]
    assert P.get(sh.id).status == S.SHADOW


def test_expire_single_and_list_between():
    a = new("AAPL", now=T0)
    b = new("MSFT", now=T0 + timedelta(minutes=1))
    s = make_setup("NVDA")
    c = P.create_shadow(s, "x", decision(s), now=T0 + timedelta(minutes=2))
    P.expire(a.id, "price moved away", now=T0 + timedelta(minutes=1))
    assert P.get(a.id).status == S.EXPIRED
    assert statuses(a.id)[-1] == ("PROPOSED", "EXPIRED")
    with pytest.raises(IllegalTransition):
        P.expire(c.id, "x")
    win = (T0, T0 + timedelta(minutes=10))
    assert [p.id for p in P.list_between(*win)] == [a.id, b.id, c.id]
    assert [p.id for p in P.list_between(*win, include_shadow=False)] == [a.id, b.id]
    assert [p.id for p in P.list_between(*win, symbol="msft", strategy="orb", side="long")] == [b.id]
    assert P.list_between(T0 + timedelta(minutes=3), T0 + timedelta(minutes=10)) == []
    assert [p.id for p in P.list_pending_for("MSFT")] == [b.id]


# ---------------------------------------------------------------- append-only audit log


@pytest.mark.parametrize("sql", ["UPDATE audit_events SET note='x'", "DELETE FROM audit_events"])
def test_database_refuses_to_rewrite_the_audit_log(db, sql):
    p = new()
    with pytest.raises(IntegrityError, match="append-only"), db.begin() as c:
        c.execute(text(sql))
    assert statuses(p.id) == [(None, "PROPOSED")]
    P.approve(p.id, "me", now=T0)  # adding events still works
    assert len(statuses(p.id)) == 2


def test_existing_database_gets_the_audit_protection(tmp_path):
    url = f"sqlite:///{(tmp_path / 'old.db').as_posix()}"
    engine = P.init_db(url)
    with engine.begin() as c:
        for op in ("update", "delete"):
            c.execute(text(f"DROP TRIGGER audit_events_no_{op}"))
    new()
    engine = P.init_db(url)
    with pytest.raises(IntegrityError, match="append-only"), engine.begin() as c:
        c.execute(text("DELETE FROM audit_events"))
    engine.dispose()


def test_demo_rewrite_restores_the_protection_even_after_an_error(db):
    new()
    with pytest.raises(RuntimeError), db.begin() as c, demo_rewrite(c):
        raise RuntimeError
    with pytest.raises(IntegrityError, match="append-only"), db.begin() as c:
        c.execute(text("DELETE FROM audit_events"))
    with db.begin() as c, demo_rewrite(c):
        c.execute(text("DELETE FROM audit_events"))


def test_size_change_at_approval_is_in_the_audit_log():
    a, b = new(), new("MSFT")
    P.approve(a.id, "me", now=T0, shares=100, note="half size")
    P.approve(b.id, "me", now=T0, shares=b.shares)
    assert P.get(a.id).events[-1].note == "half size | size 250 -> 100 shares"
    assert P.get(b.id).events[-1].note is None
