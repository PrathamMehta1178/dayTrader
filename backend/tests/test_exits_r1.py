"""R1: exit policies, higher-timeframe bars and wider stops."""

import numpy as np
import pandas as pd
import pytest

from daytrader.backtest import simulate_fill
from daytrader.costs import CostModel
from daytrader.data.resample import complete_at, higher_tf_atr, prior_daily_range, resample_bars
from daytrader.exits import ExitPolicy
from daytrader.indicators import prepare
from daytrader.ml.dataset import build_rows
from daytrader.ml.features import add_context_columns
from daytrader.ml.labeling import label_setup
from daytrader.strategies import OpeningRangeBreakout, VWAPReversion
from daytrader.strategies.base import Setup
from daytrader.strategies.stops import StopParams, WiderStops
from daytrader.strategies.timeframe import OnTimeframe

from .conftest import make_day

NY = "America/New_York"


def _random_walk_days(n_days=6, seed=0):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2026-11-02", periods=n_days)
    frames = []
    price = 100.0
    for d in days:
        steps = rng.normal(0, 0.08, 390)
        closes = price + np.cumsum(steps)
        price = closes[-1]
        frames.append(make_day(d.date().isoformat(), closes, spread=0.03 + 0.02 * rng.random()))
    return prepare(pd.concat(frames))


def test_default_policy_reproduces_label_setup():
    df = _random_walk_days()
    rng = np.random.default_rng(1)
    pol = ExitPolicy()
    assert pol.is_default
    n = 0
    for k in rng.choice(len(df) - 1, 400, replace=False):
        ts = df.index[k]
        e = float(df["close"].iat[k])
        side = "long" if rng.random() < 0.5 else "short"
        sign = 1 if side == "long" else -1
        risk = float(rng.uniform(0.05, 0.6))
        s = Setup("T", "x", side, ts, e, e - sign * risk, e + sign * risk * float(rng.uniform(0.5, 3)))
        lab = label_setup(s, df)
        res = pol.run(s, df)
        if lab is None:
            assert res is None
            continue
        n += 1
        assert res.outcome == lab.outcome
        assert res.avg_price() == pytest.approx(lab.exit_price)
        assert df.index[res.last.j] == lab.exit_time
        assert res.r_multiple(s) == pytest.approx(lab.r_multiple)
        # and the fill hook: identical Fill with the default policy object vs None
        f0, f1 = simulate_fill(s, df, 3.0), simulate_fill(s, df, 3.0, exit_policy=pol)
        if isinstance(f0, str):
            assert f0 == f1
        else:
            assert f0.exit_price == pytest.approx(f1.exit_price, rel=1e-12)
            assert (f0.outcome, f0.exit_time, f0.bars_held, f0.entry_price) == (
                f1.outcome, f1.exit_time, f1.bars_held, f1.entry_price
            )
    assert n > 300


def test_default_policy_build_rows_identical(hist):
    rng_part = [100.0, 101.0] * 7 + [100.5]
    move = [100.5] * 15 + [101.5 + 0.05 * k for k in range(1, 100)]
    df = add_context_columns(prepare(pd.concat([hist, make_day("2026-12-01", rng_part + move, volume=3000.0)])))
    day = pd.Timestamp("2026-12-01").date()
    a = build_rows("T", df, day, None, [OpeningRangeBreakout()], CostModel(5.0, 0.0), baseline_draws=3)
    b = build_rows("T", df, day, None, [OpeningRangeBreakout()], CostModel(5.0, 0.0), baseline_draws=3,
                   exit_policy=ExitPolicy())
    assert len(a) == len(b) == 1
    for k in ("r_multiple", "net_r", "cost_r", "baseline_net_r", "outcome", "net_outcome", "bars_held"):
        assert a[0][k] == pytest.approx(b[0][k]) if isinstance(a[0][k], float) else a[0][k] == b[0][k]


def _up_then_down():
    # entry 100 at bar 0; rises to 101.2 (bar 12), then falls back to 99
    closes = [100.0] + list(np.linspace(100.1, 101.2, 12)) + list(np.linspace(101.1, 99.0, 30))
    return prepare(make_day("2026-12-01", closes, spread=0.01))


def test_partial_then_breakeven():
    df = _up_then_down()
    s = Setup("T", "x", "long", df.index[0], 100.0, 99.0, 102.0)  # risk 1, target +2R
    assert label_setup(s, df).outcome == "stop"  # plain exit: full loss
    res = ExitPolicy(partial_at_r=1.0, partial_frac=0.5).run(s, df)
    assert [leg.kind for leg in res.legs] == ["partial", "breakeven"]
    assert res.legs[0].price == pytest.approx(101.0)
    assert res.legs[1].price == pytest.approx(100.0)
    assert res.r_multiple(s) == pytest.approx(0.5)
    # slippage applies to the market (breakeven) leg only
    assert res.avg_price(0.001, True) == pytest.approx(0.5 * 101.0 + 0.5 * 100.0 * 0.999)


def test_trailing_stop_locks_gain():
    df = _up_then_down()
    s = Setup("T", "x", "long", df.index[0], 100.0, 99.0, 103.0)
    res = ExitPolicy(trail_after_r=1.0, trail_r=0.5).run(s, df)
    assert res.outcome == "trail"
    # best high ~101.21 -> trail ~100.71
    assert res.r_multiple(s) == pytest.approx(0.71, abs=0.02)


def test_short_partial_mirror():
    closes = [100.0] + list(np.linspace(99.9, 98.8, 12)) + list(np.linspace(98.9, 101.0, 30))
    df = prepare(make_day("2026-12-01", closes, spread=0.01))
    s = Setup("T", "x", "short", df.index[0], 100.0, 101.0, 98.0)
    res = ExitPolicy(partial_at_r=1.0).run(s, df)
    assert [leg.kind for leg in res.legs] == ["partial", "breakeven"]
    assert res.r_multiple(s) == pytest.approx(0.5)


def test_stale_time_stop():
    closes = [100.0] * 100
    df = prepare(make_day("2026-12-01", closes, spread=0.01))
    s = Setup("T", "x", "long", df.index[0], 100.0, 99.0, 102.0)
    res = ExitPolicy(stale_bars=20, stale_min_r=0.5).run(s, df)
    assert res.outcome == "time" and res.last.j == 20
    assert ExitPolicy(max_bars=10).run(s, df).last.j == 10


def test_same_bar_stop_and_partial_counts_stop():
    closes = [100.0, 100.0]
    df = prepare(make_day("2026-12-01", closes, spread=0.01))
    df.iloc[1, df.columns.get_loc("high")] = 101.5
    df.iloc[1, df.columns.get_loc("low")] = 98.5
    s = Setup("T", "x", "long", df.index[0], 100.0, 99.0, 103.0)
    res = ExitPolicy(partial_at_r=1.0).run(s, df)
    assert [leg.kind for leg in res.legs] == ["stop"]


def test_resample_is_causal_and_labeled_by_last_minute():
    df = _random_walk_days(2)
    r = resample_bars(df, 5)
    assert r.index[0] == pd.Timestamp("2026-11-02 09:34", tz=NY)
    first = df.iloc[:5]
    assert r.iloc[0]["open"] == first["open"].iloc[0] and r.iloc[0]["close"] == first["close"].iloc[-1]
    assert r.iloc[0]["high"] == first["high"].max() and r.iloc[0]["volume"] == first["volume"].sum()
    assert len(r) == 2 * 78
    known = complete_at(df, 5)
    assert known.iloc[0] == r.index[0]
    atr5 = higher_tf_atr(df, 5)
    assert np.isnan(atr5.iloc[:4]).all() and not np.isnan(atr5.iloc[4])  # known only once complete
    # changing a future bar never changes past ATR values
    df2 = df.copy()
    df2.iloc[300, df2.columns.get_loc("high")] += 5
    atr5b = higher_tf_atr(df2, 5)
    assert np.allclose(atr5.iloc[:299].to_numpy(), atr5b.iloc[:299].to_numpy(), equal_nan=True)


def test_prior_daily_range():
    df = _random_walk_days(5)
    adr = prior_daily_range(df, 14)
    days = sorted(set(df.index.date))
    assert adr[df.index.date == days[2]].isna().all()
    rng = df.groupby(df.index.date).apply(lambda g: g["high"].max() - g["low"].min())
    assert adr[df.index.date == days[3]].iloc[0] == pytest.approx(rng.iloc[:3].mean())


def test_wider_stops_never_tighten_and_cost_floor():
    df = _random_walk_days(8, seed=3)
    df = add_context_columns(df)
    inner = VWAPReversion()
    base = inner.scan(df, "T")
    p = StopParams(max_cost_r=0.05, cost=CostModel(2.0, 0.0), target="rr", rr=2.0)
    wide = WiderStops(inner, p).scan(df, "T")
    assert len(wide) == len(base) > 0
    for a, b in zip(base, wide):
        assert b.risk_per_share >= a.risk_per_share - 1e-12
        assert b.risk_per_share >= 2 * 2e-4 * b.entry / 0.05 - 1e-9  # cost <= 0.05R
        assert b.reward_risk == pytest.approx(2.0)
        assert b.timestamp == a.timestamp and b.entry == a.entry


def test_on_timeframe_one_minute_is_identity_and_five_minute_maps_to_known_bar():
    df5 = _random_walk_days(12, seed=5)
    for strat in (OpeningRangeBreakout(), VWAPReversion()):
        a = strat.scan(df5, "T")
        b = OnTimeframe(strat, 1).scan(df5, "T")
        assert [(s.timestamp, s.side, s.stop) for s in a] == [(s.timestamp, s.side, s.stop) for s in b]
    for s in OnTimeframe(VWAPReversion(), 5).scan(df5, "T"):
        assert s.timestamp in df5.index
        assert (s.timestamp.minute - 34) % 5 == 0  # bucket's last minute (anchored at 09:30)
        assert s.entry == df5["close"].at[s.timestamp]
