"""Engine gates and replay, on synthetic bars (no network)."""

from dataclasses import replace
from datetime import date, time, timedelta

import pandas as pd
import pytest

from daytrader import proposals as P
from daytrader.engine import Engine, EngineConfig, FakeClock, StubAccount, run_replay
from daytrader.engine.replay import ReplayBarFeed
from daytrader.proposals import ProposalStatus as S
from daytrader.risk import AccountState, RiskConfig, evaluate
from daytrader.strategies import OpeningRangeBreakout

from .conftest import history, make_day

DAY = date(2026, 12, 1)
NY = "America/New_York"


@pytest.fixture(autouse=True)
def db():
    engine = P.init_db("sqlite://")
    yield engine
    engine.dispose()


def orb_day(direction=+1, volume=3000.0, day="2026-12-01"):
    # opening range 100..101, hold 100.5, breakout at 10:00, then a slow drift
    rng_part = [100.0, 101.0] * 7 + [100.5]
    hold = [100.5] * 15
    move = [100.5 + direction * 1.0 + direction * 0.01 * k for k in range(1, 60)]
    return make_day(day, rng_part + hold + move, volume=volume)


HIST_DAYS = 4  # enough for relative volume (min 3 prior sessions), keeps prepare() cheap


def loader_for(days: dict[str, pd.DataFrame], until="10:10"):
    """Loader with a few flat history sessions + the given session, cut at `until`."""
    hist = history(HIST_DAYS, end=DAY.isoformat())

    def load(symbol, day, history_days):
        today = days.get(symbol, make_day(DAY.isoformat(), [100.0]))
        both = pd.concat([hist, today])
        # every session cut at `until`: relative volume only compares the same minutes
        return both[both.index.strftime("%H:%M") < until]

    return load


CLOSES = {d: time(16, 0) for d in pd.bdate_range("2026-10-01", "2026-12-31").date}


def cfg(**kw) -> EngineConfig:
    base = EngineConfig(model=None, proposal_ttl_minutes=5, max_drift_r=0)
    return replace(base, **kw)


def replay(symbols, config, days=None, until="10:10", start=time(9, 58), **kw):
    """Replay from `start` (earlier bars are warm-up) to `until`: few prepare() calls."""
    days = days if days is not None else {s: orb_day() for s in symbols}
    return run_replay(
        DAY, symbols, config, closes=CLOSES, loader=loader_for(days, until), start=start,
        strategies=[OpeningRangeBreakout()], **({"account": StubAccount()} | kw),
    )


def rows():
    return P.list_recent(500, include_shadow=True)[::-1]


# ---------------------------------------------------------------- gate 1: strategy


def test_disabled_strategy_never_proposes():
    eng = replay(["AAA"], cfg())  # nothing enabled: the default
    assert [d.status for d in eng.decisions] == ["SHADOW"]
    (p,) = rows()
    assert p.status == S.SHADOW and p.strategy == "orb" and p.side == "long"
    assert p.created_at == pd.Timestamp("2026-12-01 10:01", tz=NY)  # bar 10:00 closes at 10:01
    assert p.trail["shadow_reason"].startswith("strategy_disabled")
    assert [g["name"] for g in p.trail["gates"]] == ["strategy", "model", "risk", "daily_budget"]
    assert p.trail["gates"][0]["passed"] is False
    assert p.shares > 0  # what sizing would have been, for research
    assert P.list_pending() == [] and P.active_symbols() == []


def test_default_config_enables_nothing():
    from daytrader.config import Settings

    c = EngineConfig.from_settings(Settings(_env_file=None))
    assert c.enabled_for_live == frozenset()
    assert c.daily_budget == 3
    assert c.model == "latest"
    assert EngineConfig().enabled_for_live == frozenset()


# ---------------------------------------------------------------- all gates pass


def test_enabled_and_passing_yields_proposed_with_trail():
    eng = replay(["AAA"], cfg(enabled_for_live=frozenset({"orb"}), proposal_ttl_minutes=60))
    (d,) = eng.decisions
    assert d.status == "PROPOSED" and d.reason is None
    p = P.get(d.proposal_id)
    assert p.events[0].to_status == "PROPOSED" and p.events[0].from_status is None
    t = p.trail
    assert all(g["passed"] for g in t["gates"])
    assert {c["name"] for c in t["checks"]} >= {"breakout", "relative_volume", "vwap_side", "range_width"}
    assert t["risk"]["approved"] is True and len(t["risk"]["sizing"]["steps"]) == 5
    assert t["engine"]["mode"] == "replay" and t["engine"]["config"]["enabled_for_live"] == ["orb"]
    assert "shadow_reason" not in t and p.to_dict()["shadow_reason"] is None
    # shares equal a direct risk.evaluate at the same moment
    setup = d.setup
    acct = AccountState(equity=100_000, buying_power=200_000, last_equity=100_000)
    now = pd.Timestamp("2026-12-01 10:01", tz=NY).to_pydatetime()
    direct = evaluate(setup, acct, now, 359, RiskConfig())
    assert p.shares == direct.shares > 0
    # nobody approved it; the end-of-session sweep expired it
    assert P.get(d.proposal_id).status == S.EXPIRED


def test_proposal_expires_after_ttl_on_engine_clock():
    eng = replay(["AAA"], cfg(enabled_for_live=frozenset({"orb"}), proposal_ttl_minutes=5))
    (d,) = eng.decisions
    p = P.get(d.proposal_id)
    assert p.status == S.EXPIRED
    exp = [e for e in p.events if e.to_status == "EXPIRED"][0]
    # expired by the periodic sweep during the replay (not only the end-of-session one)
    assert exp.at < pd.Timestamp("2026-12-01 10:10", tz=NY)


# ---------------------------------------------------------------- gate 2: model


def test_configured_model_missing_means_shadow():
    eng = replay(["AAA"], cfg(enabled_for_live=frozenset({"orb"}), model="no-such-version"))
    (d,) = eng.decisions
    assert d.status == "SHADOW" and d.reason.startswith("model_unavailable")


class _FakeResult:
    def __init__(self, er):
        self.expected_r, self.threshold, self.model_version = er, 0.05, "test"
        self.score_label = "expected net R"

    @property
    def score(self):
        return self.expected_r

    def to_dict(self):
        return {"score": self.expected_r, "model_version": "test", "threshold": self.threshold}


class _FakeScorer:
    def __init__(self, er):
        self.er = er

    def score_features(self, feats):
        assert "reward_risk" in feats
        return _FakeResult(self.er)


@pytest.mark.parametrize("er,status", [(0.2, "PROPOSED"), (-0.1, "SHADOW")])
def test_model_gate_threshold(er, status):
    eng = replay(["AAA"], cfg(enabled_for_live=frozenset({"orb"}), model="latest"), scorer=_FakeScorer(er))
    (d,) = eng.decisions
    assert d.status == status and d.score == er
    p = P.get(d.proposal_id)
    assert p.ml_score == er and p.model_version == "test"
    if status == "SHADOW":
        assert d.reason.startswith("model_below_threshold")


# ---------------------------------------------------------------- gate 3: risk


def test_pending_proposals_count_toward_max_positions():
    c = cfg(enabled_for_live=frozenset({"orb"}), proposal_ttl_minutes=60,
            risk=RiskConfig(max_open_positions=2))
    eng = replay(["AAA", "BBB", "CCC"], c)
    assert [(d.setup.symbol, d.status) for d in eng.decisions] == [
        ("AAA", "PROPOSED"), ("BBB", "PROPOSED"), ("CCC", "SHADOW"),
    ]
    ccc = eng.decisions[-1]
    assert ccc.reason.startswith("risk_blocked") and "max_open_positions" in ccc.reason
    risk = P.get(ccc.proposal_id).trail["risk"]
    mop = next(c for c in risk["checks"] if c["name"] == "max_open_positions")
    assert mop["value"] == 2 and mop["passed"] is False


def test_open_positions_and_pending_dedupe_by_symbol():
    # an open AAA position plus a pending BBB proposal = 2 held ideas
    c = cfg(enabled_for_live=frozenset({"orb"}), proposal_ttl_minutes=60, risk=RiskConfig(max_open_positions=2))
    eng = replay(["BBB", "CCC"], c, account=StubAccount(open_positions=["AAA"]))
    assert [d.status for d in eng.decisions] == ["PROPOSED", "SHADOW"]


def test_no_entries_near_close():
    c = cfg(enabled_for_live=frozenset({"orb"}), risk=RiskConfig(no_entry_minutes_before_close=400))
    eng = replay(["AAA"], c)
    (d,) = eng.decisions
    assert d.status == "SHADOW" and "time_to_close" in d.reason


# ---------------------------------------------------------------- gate 4: daily budget


def test_daily_budget_k_respected():
    c = cfg(enabled_for_live=frozenset({"orb"}), daily_budget=2, proposal_ttl_minutes=1)
    eng = replay(["AAA", "BBB", "CCC", "DDD"], c)
    assert [d.status for d in eng.decisions] == ["PROPOSED", "PROPOSED", "SHADOW", "SHADOW"]
    assert all(d.reason.startswith("budget_exhausted") for d in eng.decisions[2:])
    # expired proposals still count: the budget is per session, not per pending slot
    start = pd.Timestamp("2026-12-01", tz=NY).to_pydatetime()
    assert len(P.list_between(start, start + timedelta(days=1), include_shadow=False)) == 2


# ---------------------------------------------------------------- dedupe, drift, replay


def test_one_signal_per_strategy_symbol_side_day_across_restarts():
    replay(["AAA"], cfg())
    n = len(rows())
    replay(["AAA"], cfg())  # same DB, new engine: nothing new
    assert len(rows()) == n == 1


def test_expire_when_price_moves_away():
    c = cfg(enabled_for_live=frozenset({"orb"}), proposal_ttl_minutes=240, max_drift_r=0.3)
    eng = replay(["AAA"], c, until="10:35")
    p = P.get(eng.decisions[0].proposal_id)
    assert p.status == S.EXPIRED
    assert "moved" in p.events[-1].note and p.events[-1].actor == "engine"


def test_replay_is_deterministic():
    def run():
        P.init_db("sqlite://")
        replay(["AAA", "BBB"], cfg(enabled_for_live=frozenset({"orb"}), daily_budget=1),
               days={"AAA": orb_day(+1), "BBB": orb_day(-1)})
        return [
            (p.symbol, p.strategy, p.side, p.status, p.created_at, p.shares, p.entry, p.trail, [
                (e.from_status, e.to_status, e.at, e.note) for e in p.events
            ])
            for p in rows()
        ]

    a, b = run(), run()
    assert a == b and len(a) == 2
    assert [(r[0], r[2], r[3]) for r in a] == [("AAA", "long", "EXPIRED"), ("BBB", "short", "SHADOW")]


def test_speed_sleeps_per_minute_and_clock_is_bar_close():
    delays, seen = [], []
    clock = FakeClock(pd.Timestamp("2026-12-01 09:30", tz=NY))
    feed = ReplayBarFeed(["AAA"], DAY, clock, speed=60, loader=loader_for({}, until="09:35"), sleep=delays.append)
    feed.add_listener(lambda sym, frame: seen.append((frame.index[-1], clock())))
    feed.warmup()
    feed.run()
    assert delays == [1.0] * 5
    assert [str(ts.time()) for ts, _ in seen] == ["09:30:00", "09:31:00", "09:32:00", "09:33:00", "09:34:00"]
    assert all(now == (ts + pd.Timedelta(minutes=1)).tz_convert("UTC") for ts, now in seen)
    assert len(feed.frames["AAA"]) == HIST_DAYS * 5 + 5


def test_start_time_moves_earlier_bars_into_warmup():
    clock = FakeClock(pd.Timestamp("2026-12-01 09:33", tz=NY))
    feed = ReplayBarFeed(["AAA"], DAY, clock, loader=loader_for({}, until="09:35"), start=time(9, 33))
    seen = []
    feed.add_listener(lambda sym, frame: seen.append(frame.index[-1].strftime("%H:%M")))
    feed.warmup()
    assert feed.frames["AAA"].index[-1] == pd.Timestamp("2026-12-01 09:32", tz=NY)
    feed.run()
    assert seen == ["09:33", "09:34"]


def test_replay_refuses_today_or_future():
    with pytest.raises(ValueError):
        run_replay(pd.Timestamp.now(tz=NY).date(), ["AAA"], cfg(), closes=CLOSES, loader=loader_for({}))


def test_engine_works_as_live_listener():
    """Same engine behind the LiveBarFeed interface, with an explicit clock."""
    import asyncio
    from types import SimpleNamespace

    from daytrader.data.live import LiveBarFeed

    today = orb_day()
    feed = LiveBarFeed(["AAA"])
    feed.frames["AAA"] = pd.concat([history(HIST_DAYS, end=DAY.isoformat()), today.iloc[:30]])  # through 09:59
    clock = FakeClock(pd.Timestamp("2026-12-01 10:01", tz=NY))
    eng = Engine(cfg(), account=StubAccount(), clock=clock, closes=CLOSES, strategies=[OpeningRangeBreakout()])
    feed.add_listener(eng.on_bar)
    row = today.iloc[30]
    bar = SimpleNamespace(symbol="AAA", timestamp=today.index[30].tz_convert("UTC").to_pydatetime(),
                          **{k: float(row[k]) for k in ("open", "high", "low", "close", "volume")})
    asyncio.run(feed.on_bar(bar))
    assert [d.status for d in eng.decisions] == ["SHADOW"]


def test_engine_publishes_to_dashboard_bus(monkeypatch):
    from daytrader.api import events

    got = []
    monkeypatch.setattr(events, "publish", lambda ev: got.append(ev) or True)
    replay(["AAA", "BBB"], cfg(enabled_for_live=frozenset({"orb"}), daily_budget=1))
    kinds = [(e["type"], e["proposal"]["symbol"], e["proposal"]["status"]) for e in got]
    assert kinds[:2] == [("proposal.created", "AAA", "PROPOSED"), ("proposal.created", "BBB", "SHADOW")]
    assert ("proposal.updated", "AAA", "EXPIRED") in kinds
    assert got[1]["proposal"]["shadow_reason"].startswith("budget_exhausted")
