"""Journal & stats (#34): stats math, hypothetical labeling of never-traded proposals with the
backtest fill model, the label cache, wash-sale flags, notes/tags, CSV export. No network."""

from __future__ import annotations

import csv
import io
from datetime import date, datetime, timedelta, timezone

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import sessionmaker

from daytrader import proposals as P
from daytrader.api.app import create_app
from daytrader.config import Settings
from daytrader.journal import outcomes as O
from daytrader.journal import service as J
from daytrader.journal.stats import Row, decision_stats, max_drawdown, outcome_stats
from daytrader.journal.wash import flag_wash_sales
from daytrader.proposals.db import make_engine
from daytrader.proposals.models import Base, HypotheticalOutcome, JournalEntry
from daytrader.risk import AccountState, RiskConfig, evaluate
from daytrader.strategies.base import Setup

from .conftest import make_day

NY = "America/New_York"
DAY = "2026-12-01"
SIGNAL_I = 30  # 10:00 ET
LATER = datetime(2026, 12, 5, 15, tzinfo=timezone.utc)  # the labeler's "now": DAY is over


@pytest.fixture
def sf():
    engine = make_engine("sqlite://")
    Base.metadata.create_all(engine)
    yield sessionmaker(engine, expire_on_commit=False)
    engine.dispose()


def bars_up() -> pd.DataFrame:
    """Flat at 100 to the signal bar, then up 0.5 a bar: a long 100/99/102 hits its target."""
    return make_day(DAY, [100.0] * (SIGNAL_I + 1) + [100.5, 101.0, 101.5, 102.0, 102.5])


def bars_down() -> pd.DataFrame:
    return make_day(DAY, [100.0] * (SIGNAL_I + 1) + [99.6, 99.2, 98.8, 98.4, 98.0, 97.6])


def levels(side: str) -> tuple[float, float, float]:
    return (100.0, 99.0, 102.0) if side == "long" else (100.0, 101.0, 98.0)


def make_setup(symbol="AAPL", side="long", ts=None, features=None) -> Setup:
    ts = ts if ts is not None else bars_up().index[SIGNAL_I]
    e, st, t = levels(side)
    return Setup(symbol, "orb", side, ts, e, st, t, features=features if features is not None else {"atr_pct": 0.05})


def decision(setup: Setup, now: datetime):
    return evaluate(setup, AccountState(equity=100_000.0, buying_power=400_000.0), now, 120, RiskConfig())


def shadow(sf, symbol="AAPL", side="long", ts=None, features=None) -> int:
    setup = make_setup(symbol, side, ts, features)
    created = setup.timestamp.tz_convert("UTC").to_pydatetime() + timedelta(minutes=1)
    with sf() as s:
        p = P.create_shadow(setup, "strategy not enabled", decision(setup, created), now=created, session=s)
        s.commit()
        return p.id


def proposed(sf, symbol="AAPL", side="long", when: datetime | None = None) -> int:
    when = when or datetime(2026, 12, 1, 15, tzinfo=timezone.utc)
    setup = make_setup(symbol, side, pd.Timestamp(when).tz_convert(NY).floor("min"))
    with sf() as s:
        p = P.create_from_setup(setup, decision(setup, when), ttl_minutes=5, now=when, session=s)
        s.commit()
        return p.id


def trade(sf, symbol="AAPL", side="long", when=None, fill=100.0, exit_px=102.0, qty=10, hold_min=30) -> int:
    when = when or datetime(2026, 12, 1, 15, tzinfo=timezone.utc)
    pid = proposed(sf, symbol, side, when)
    with sf() as s:
        P.approve(pid, "trader", now=when, session=s)
        P.mark_submitted(pid, f"b{pid}", now=when, session=s)
        P.mark_filled(pid, fill, qty, filled_at=when + timedelta(minutes=1), session=s)
        P.close(pid, exit_px, "target" if exit_px != fill else "time", closed_at=when + timedelta(minutes=1 + hold_min), session=s)
        s.commit()
    return pid


# ---------------------------------------------------------------- stats math


def row(pid, r, pnl, status="CLOSED", kind="trade", source="actual", minute=0, hold=10.0, side="long", strategy="orb"):
    t = datetime(2026, 12, 1, 15, tzinfo=timezone.utc) + timedelta(minutes=minute)
    return Row(
        proposal_id=pid, day=date(2026, 12, 1), created_at=t, symbol="AAPL", strategy=strategy, side=side,
        status=status, kind=kind, shares=10, entry=100, stop=99, target=102, source=source,
        entry_at=t, exit_at=t + timedelta(minutes=hold), pnl=pnl, r=r,
    )  # fmt: skip


def test_max_drawdown():
    assert max_drawdown([]) == 0
    assert max_drawdown([-5, -5]) == 10  # from the starting 0
    assert max_drawdown([100, -100, 200, -50]) == 100
    assert max_drawdown([1, 2, 3]) == 0


def test_outcome_stats_math():
    rows = [row(1, 1.0, 100, minute=0, hold=10), row(2, -1.0, -100, minute=1, hold=20),
            row(3, 2.0, 200, minute=2, hold=30), row(4, -0.5, -50, minute=3, hold=40),
            row(5, None, None, status="FILLED", kind="open", source=None)]  # fmt: skip
    st = outcome_stats(rows)
    assert st["count"] == 4 and st["wins"] == 2 and st["losses"] == 2
    assert st["win_rate"] == 0.5
    assert st["avg_r"] == pytest.approx(0.375)
    assert st["total_r"] == pytest.approx(1.5)
    assert st["avg_pnl"] == pytest.approx(37.5)
    assert st["total_pnl"] == 150
    assert st["max_drawdown"] == 100
    assert st["max_drawdown_r"] == pytest.approx(1.0)
    assert st["avg_hold_min"] == 25.0


def test_outcome_stats_orders_by_exit_time_and_handles_empty():
    # same trades, the loss closes first: drawdown is measured in exit order
    rows = [row(1, 1.0, 100, minute=10), row(2, -1.0, -100, minute=0)]
    assert outcome_stats(rows)["max_drawdown"] == 100
    empty = outcome_stats([])
    assert empty["count"] == 0 and empty["win_rate"] is None and empty["avg_r"] is None and empty["max_drawdown"] == 0


def test_decision_stats_approval_rate():
    rows = [row(i, None, None, status=st, kind="x", source=None) for i, st in enumerate(
        ["CLOSED", "CANCELLED", "FILLED", "REJECTED", "EXPIRED", "EXPIRED", "PROPOSED", "SHADOW", "SHADOW"])]  # fmt: skip
    d = decision_stats(rows)
    assert d == {"proposed": 7, "approved": 3, "rejected": 1, "expired": 2, "cancelled": 1, "pending": 1,
                 "approval_rate": 0.5}  # fmt: skip
    assert decision_stats([])["approval_rate"] is None


# ---------------------------------------------------------------- hypothetical labeling


def test_label_target_net_of_costs(sf):
    pid = shadow(sf)
    with sf() as s:
        out = O.label(P.get(pid, session=s), bars_up())
    assert out["status"] == "ok" and out["outcome"] == "target"
    fill = 100.0 * (1 + 2.0 / 1e4)  # next bar's open + 2 bps (floor; 10% of 0.05% ATR is less)
    assert out["entry_price"] == pytest.approx(fill, abs=1e-4)
    assert out["exit_price"] == 102.0  # resting limit: no slippage
    assert out["net_r"] == pytest.approx(102.0 - fill, abs=1e-4)
    assert out["slippage_bps"] == 2.0
    with sf() as s:
        shares = P.get(pid, session=s).shares
    assert shares > 0 and out["pnl"] == pytest.approx(round((102.0 - fill) * shares, 2))
    assert out["entry_at"] == bars_up().index[SIGNAL_I + 1].tz_convert("UTC").to_pydatetime()


def test_label_stop_pays_slippage_and_uses_atr_cost(sf):
    pid = shadow(sf, features={"atr_pct": 0.5})  # 10% of 0.5% = 5 bps per side
    with sf() as s:
        out = O.label(P.get(pid, session=s), bars_down())
    assert out["outcome"] == "stop" and out["slippage_bps"] == 5.0
    fill, exit_px = 100.0 * 1.0005, 99.0 * (1 - 0.0005)
    assert out["exit_price"] == pytest.approx(exit_px, abs=1e-4)
    assert out["net_r"] == pytest.approx(exit_px - fill, abs=1e-4)
    assert out["net_r"] < -1  # costs make a stop worse than -1R


def test_label_short_and_skips(sf):
    short = shadow(sf, side="short")
    with sf() as s:
        out = O.label(P.get(short, session=s), bars_down())
        assert out["outcome"] == "target" and out["net_r"] > 1.9
        p = P.get(short, session=s)
        assert O.label(p, pd.DataFrame())["skip_reason"] == "no_bars"
        assert O.label(p, make_day("2026-12-02", [100.0]))["skip_reason"] == "no_signal_bar"
        gap = make_day(DAY, [100.0] * (SIGNAL_I + 1) + [95.0], opens=[100.0] * (SIGNAL_I + 1) + [95.0])
        assert O.label(p, gap)["skip_reason"] == "gapped"
        p.trail = {k: v for k, v in p.trail.items() if k != "setup"}
        assert O.label(p, bars_down())["skip_reason"] == "no_signal_time"


def test_time_exit_before_a_half_day_close(sf):
    pid = shadow(sf)
    flat = make_day(DAY, [100.0]).iloc[:210]  # half day: last bar 12:59
    with sf() as s:
        out = O.label(P.get(pid, session=s), flat)
    assert out["outcome"] == "time"
    assert pd.Timestamp(out["exit_at"]).tz_convert(NY) <= pd.Timestamp(f"{DAY} 12:55", tz=NY)


class Loader:
    def __init__(self, frames=None, fail=False):
        self.calls = []
        self.frames = frames or {}
        self.fail = fail

    def __call__(self, symbol, start, end, feed="sip"):
        self.calls.append((symbol, start, feed))
        if self.fail:
            raise RuntimeError("ALPACA_API_KEY is not set.")
        return self.frames.get(symbol, pd.DataFrame())


def test_labeler_caches_once_per_symbol_day(sf):
    a1, a2, m = shadow(sf), shadow(sf, side="short"), shadow(sf, "MSFT")
    rej = proposed(sf, "NVDA", when=bars_up().index[SIGNAL_I].tz_convert("UTC").to_pydatetime())
    with sf() as s:
        P.reject(rej, "trader", "news", session=s)
        s.commit()
    loader = Loader({"AAPL": bars_up(), "MSFT": bars_up()})
    lab = O.OutcomeLabeler(sf, loader, clock=lambda: LATER)
    assert lab.run() == {"labeled": 3, "skipped": 1, "failed": 0}  # NVDA: no bars
    assert sorted(c[0] for c in loader.calls) == ["AAPL", "MSFT", "NVDA"]
    assert all(c[2] == "sip" for c in loader.calls)
    with sf() as s:
        got = {h.proposal_id: h for h in s.scalars(select(HypotheticalOutcome)).all()}
    assert got[a1].outcome == "target" and got[a2].outcome == "stop" and got[m].status == "ok"
    assert got[rej].status == "skipped" and got[rej].skip_reason == "no_bars"
    assert lab.run() == {"labeled": 0, "skipped": 0, "failed": 0}
    assert len(loader.calls) == 3  # cached: never recomputed


def test_labeler_waits_for_the_session_to_end_and_retries_failures(sf):
    shadow(sf)
    loader = Loader(fail=True)
    lab = O.OutcomeLabeler(sf, loader, clock=lambda: datetime(2026, 12, 1, 18, tzinfo=timezone.utc))
    assert lab.run()["failed"] == 0 and loader.calls == []  # same day: not yet
    lab.clock = lambda: LATER
    assert lab.run()["failed"] == 1 and "ALPACA_API_KEY" in lab.last_error
    assert lab.run()["failed"] == 1 and len(loader.calls) == 1  # retry is held off
    with sf() as s:
        assert s.scalars(select(HypotheticalOutcome)).all() == []  # failures are not cached
    lab.retry_after_s = 0
    loader.fail, loader.frames = False, {"AAPL": bars_up()}
    assert lab.run()["labeled"] == 1 and lab.last_error is None


def test_labeler_is_single_flight(sf):
    shadow(sf)
    lab = O.OutcomeLabeler(sf, Loader({"AAPL": bars_up()}), clock=lambda: LATER)
    lab._lock.acquire()
    try:
        assert lab.running and lab.run() == {"labeled": 0, "skipped": 0, "failed": 0}
    finally:
        lab._lock.release()


# ---------------------------------------------------------------- wash sales


def exec_row(pid, symbol="AAPL", side="long", entry_day=1, exit_day=None, pnl=-50.0, kind="trade"):
    base = datetime(2026, 11, 30, 15, tzinfo=timezone.utc)
    entry = base + timedelta(days=entry_day)
    exit_ = base + timedelta(days=exit_day if exit_day is not None else entry_day, minutes=30)
    return Row(proposal_id=pid, day=entry.date(), created_at=entry, symbol=symbol, strategy="orb", side=side,
               status="CLOSED" if kind == "trade" else "FILLED", kind=kind, shares=10, entry=100, stop=99,
               target=102, source="actual" if kind == "trade" else None, entry_at=entry,
               exit_at=exit_ if kind == "trade" else None, pnl=pnl if kind == "trade" else None)  # fmt: skip


def test_wash_sale_after_before_and_not():
    rows = [
        exec_row(1, entry_day=1, pnl=-50),  # loss sold day 1 ...
        exec_row(2, entry_day=11, pnl=20),  # ... bought again 10 days later: wash
        exec_row(3, "MSFT", entry_day=1, pnl=-30),  # other symbol bought 10 days later? no
        exec_row(4, "MSFT", entry_day=45, pnl=10),  # 44 days: outside the window
        exec_row(5, "NVDA", entry_day=20, pnl=-40),  # loss after a buy 5 days before (the reverse)
        exec_row(6, "NVDA", entry_day=15, kind="open"),  # still held
        exec_row(7, "AMD", entry_day=1, pnl=25),  # a gain is never a wash sale
        exec_row(8, "AMD", entry_day=3, pnl=-5, side="short"),  # short loss, long re-entry: other direction
    ]
    flags = flag_wash_sales(rows)
    assert set(flags) == {1, 5}
    assert flags[1]["matches"][0]["proposal_id"] == 2 and flags[1]["matches"][0]["days"] == 10
    assert flags[5]["matches"][0] == {"proposal_id": 6, "entry_at": rows[5].entry_at.isoformat(), "days": -5}
    assert "no tax effect" in flags[1]["note"] and flags[1]["loss"] == -50


def test_wash_sale_boundary_and_short_mirror():
    rows = [exec_row(1, entry_day=1, pnl=-1), exec_row(2, entry_day=31, pnl=1),  # exactly 30 days: wash
            exec_row(3, "TSLA", side="short", entry_day=1, pnl=-1), exec_row(4, "TSLA", side="short", entry_day=8, pnl=5)]  # fmt: skip
    assert set(flag_wash_sales(rows)) == {1, 3}


# ---------------------------------------------------------------- API


@pytest.fixture
def make_client(sf):
    clients = []

    def _make(**kw):
        kw.setdefault("poll_interval", None)
        kw.setdefault("clock", lambda: LATER)
        c = TestClient(create_app(Settings(_env_file=None), sf, **kw))
        c.__enter__()
        clients.append(c)
        return c

    yield _make
    for c in clients:
        c.__exit__(None, None, None)


def test_journal_rows_actual_outcomes_and_wash_flag(make_client, sf):
    t0 = datetime(2026, 12, 1, 15, tzinfo=timezone.utc)
    win = trade(sf, when=t0, fill=100.0, exit_px=102.0, qty=10, hold_min=30)
    loss = trade(sf, when=t0 + timedelta(days=1), fill=100.0, exit_px=99.5, qty=10, hold_min=10)
    again = trade(sf, when=t0 + timedelta(days=2), fill=100.0, exit_px=100.0, qty=10)
    rej = proposed(sf, "MSFT", when=t0)
    with sf() as s:
        P.reject(rej, "trader", "spread too wide", session=s)
        s.commit()
    shadow(sf, "NVDA")
    c = make_client(bars_loader=Loader())
    j = c.get("/api/journal").json()
    assert [r["proposal_id"] for r in j["items"]] == [again, loss, rej, win]  # newest first, no shadow
    by = {r["proposal_id"]: r for r in j["items"]}
    assert by[win]["pnl"] == 20.0 and by[win]["r"] == 2.0 and by[win]["hold_min"] == 30.0
    assert by[win]["source"] == "actual" and by[win]["link"] == f"/proposals/{win}"
    assert by[loss]["r"] == -0.5
    # a same-symbol buy the day before and the day after the losing sale
    assert [m["proposal_id"] for m in by[loss]["wash_sale"]["matches"]] == [win, again]
    assert by[win]["wash_sale"] is None and by[rej]["kind"] == "rejected"
    assert by[rej]["reject_reason"] == "spread too wide"
    trades = c.get("/api/journal", params={"scope": "trades"}).json()
    assert {r["proposal_id"] for r in trades["items"]} == {win, loss, again}
    assert c.get("/api/journal", params={"scope": "shadow"}).json()["count"] == 1
    assert c.get("/api/journal", params={"scope": "bogus"}).status_code == 422
    day2 = c.get("/api/journal", params={"start": "2026-12-02", "end": "2026-12-02"}).json()
    assert [r["proposal_id"] for r in day2["items"]] == [loss]
    assert day2["items"][0]["wash_sale"]  # the matching buy is outside the range but still seen


def test_stats_endpoint_actual_and_hypothetical(make_client, sf):
    t0 = datetime(2026, 12, 1, 15, tzinfo=timezone.utc)
    trade(sf, when=t0, fill=100.0, exit_px=102.0, qty=10)
    trade(sf, "MSFT", "short", when=t0, fill=100.0, exit_px=101.0, qty=10)
    shadow(sf)  # target
    shadow(sf, side="short")  # stop
    loader = Loader({"AAPL": bars_up()})
    c = make_client(bars_loader=loader)

    first = c.get("/api/journal/stats").json()
    assert first["labeling"]["pending"] == 2 and first["labeling"]["running"] is True
    assert first["hypothetical"]["overall"]["count"] == 0  # read from the cache only
    second = c.get("/api/journal/stats").json()  # the background task filled the cache
    assert second["labeling"]["pending"] == 0 and len(loader.calls) == 1

    a = second["actual"]["overall"]
    assert a["count"] == 2 and a["wins"] == 1 and a["total_pnl"] == 10.0 and a["avg_r"] == 0.5
    assert a["approval_rate"] == 1.0 and a["proposed"] == 2 and a["rejected"] == 0
    assert {g["key"]: g["total_pnl"] for g in second["actual"]["by_side"]} == {"long": 20.0, "short": -10.0}
    assert [g["key"] for g in second["actual"]["by_day"]] == ["2026-12-01"]

    h = second["hypothetical"]
    assert h["overall"]["count"] == 2 and h["overall"]["wins"] == 1
    assert [g["key"] for g in h["by_kind"]] == ["shadow"]
    long_r = 102.0 - 100.0 * 1.0002  # target, entry slipped 2 bps
    short_r = 100.0 * 0.9998 - 101.0 * 1.0002  # stopped, both sides slipped
    assert h["overall"]["avg_r"] == pytest.approx((long_r + short_r) / 2, abs=1e-3)
    assert "next bar's open" in second["method"]


def test_notes_tags_and_csv(make_client, sf):
    pid = trade(sf, fill=100.0, exit_px=99.0)
    c = make_client(bars_loader=Loader())
    r = c.put(f"/api/journal/{pid}", json={"notes": "=HYPERLINK(\"x\") chased the entry", "tags": ["FOMO", " fomo ", "Late entry"]})
    assert r.status_code == 200, r.text
    assert r.json()["tags"] == ["fomo", "late entry"] and r.json()["actor"] == "trader"
    assert c.put(f"/api/journal/{pid}", json={"tags": ["x" * 33]}).status_code == 422
    assert c.put("/api/journal/9999", json={"notes": "?"}).status_code == 404
    c.put(f"/api/journal/{pid}", json={"tags": ["fomo"]})  # notes kept
    item = c.get("/api/journal").json()["items"][0]
    assert item["notes"].startswith("=HYPERLINK") and item["tags"] == ["fomo"]
    with sf() as s:
        assert s.get(JournalEntry, pid).updated_at is not None

    res = c.get("/api/journal/export.csv", params={"scope": "all"})
    assert res.status_code == 200 and res.headers["content-type"].startswith("text/csv")
    assert "attachment" in res.headers["content-disposition"]
    rows = list(csv.DictReader(io.StringIO(res.text)))
    assert len(rows) == 1 and rows[0]["proposal_id"] == str(pid)
    assert rows[0]["notes"].startswith("'=HYPERLINK")  # spreadsheet formula injection defused
    assert rows[0]["pnl"] == "-10.0" and rows[0]["r"] == "-1.0" and rows[0]["tags"] == "fomo"


def test_journal_rows_are_deleted_with_their_proposal(sf):
    pid = shadow(sf)
    O.OutcomeLabeler(sf, Loader({"AAPL": bars_up()}), clock=lambda: LATER).run()
    with sf() as s:
        J.save_entry(s, pid, notes="n", tags=["t"], now=LATER)
        s.commit()
    from sqlalchemy import delete

    from daytrader.proposals.db import demo_rewrite
    from daytrader.proposals.models import AuditEvent, Proposal

    with sf() as s:  # the way scripts/seed_demo.py --clear deletes
        with demo_rewrite(s.connection()):
            s.execute(delete(AuditEvent).where(AuditEvent.proposal_id == pid))
            s.execute(delete(Proposal).where(Proposal.id == pid))
        s.commit()
        assert s.scalars(select(JournalEntry)).all() == [] and s.scalars(select(HypotheticalOutcome)).all() == []
