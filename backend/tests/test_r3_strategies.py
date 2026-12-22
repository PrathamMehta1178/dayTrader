"""R3 strategies: trend pullback and gap plays."""

import numpy as np
import pandas as pd

from daytrader.indicators import prepare
from daytrader.strategies.daily_context import add_daily_context
from daytrader.strategies.gap import GapParams, GapPlay
from daytrader.strategies.trend_pullback import TrendPullback, TrendPullbackParams

from .conftest import make_day

NY = "America/New_York"
DAY = pd.Timestamp("2026-12-01", tz=NY)


def _wide_history(n=15, end="2026-11-30", price=100.0):
    """Days with a ~2% range so the ADR is realistic."""
    days = pd.bdate_range(end=end, periods=n)
    return pd.concat([make_day(d.date().isoformat(), price + np.sin(np.linspace(0, 3 * np.pi, 390))) for d in days])


def _trend_day(direction=+1, volume=3000.0, open_px=100.0):
    climb = list(open_px + direction * np.linspace(0, 2, 45))
    pb = list(open_px + direction * np.linspace(2, 1.35, 8))[1:]
    rev = [open_px + direction * 1.75]
    rest = list(open_px + direction * np.linspace(1.8, 3, 60))
    return make_day("2026-12-01", climb + pb + rev + rest, volume=volume, spread=0.02)


def test_trend_pullback_long_fires_with_trail():
    df = prepare(pd.concat([_wide_history(), _trend_day(+1)]))
    setups = TrendPullback().scan(df, "T", start=DAY)
    assert len(setups) == 1
    s = setups[0]
    assert s.side == "long" and s.timestamp.strftime("%H:%M") == "10:22"
    assert s.stop < s.entry < s.target and abs(s.reward_risk - 2.0) < 1e-9
    assert s.risk_per_share / s.entry >= 0.005 - 1e-12
    assert all(c.passed for c in s.checks)
    assert {c.name for c in s.checks} >= {"in_play_rel_volume", "trend_from_open", "pullback_to_support", "reversal_bar"}
    # evaluate() works standalone on a frame without precomputed columns
    i = df.index.get_loc(s.timestamp)
    assert TrendPullback().evaluate(df, i, "T").entry == s.entry


def test_trend_pullback_short_mirror():
    df = prepare(pd.concat([_wide_history(), _trend_day(-1)]))
    setups = TrendPullback().scan(df, "T", start=DAY)
    assert [s.side for s in setups] == ["short"]
    assert setups[0].target < setups[0].entry < setups[0].stop


def test_trend_pullback_needs_volume():
    df = prepare(pd.concat([_wide_history(), _trend_day(+1, volume=1000.0)]))
    assert TrendPullback().scan(df, "T", start=DAY) == []


def test_gap_go_and_fill():
    hist = _wide_history()
    # Gap up 3% (open 103 vs prior close ~100), range 103..103.5 for 15 min, then breakout up.
    orng = [103.0, 103.5] * 7 + [103.2]
    up = list(np.linspace(103.6, 105, 60))
    df = prepare(pd.concat([hist, make_day("2026-12-01", orng + up, volume=5000.0, spread=0.02)]))
    s = GapPlay(GapParams(mode="go")).scan(df, "T", start=DAY)
    assert [x.side for x in s] == ["long"] and abs(s[0].reward_risk - 2.0) < 1e-9
    assert GapPlay(GapParams(mode="fill")).scan(df, "T", start=DAY) == []
    # Same gap, but it fails: breaks the opening-range low -> fade short toward the prior close.
    down = list(np.linspace(102.9, 101.5, 60))
    df = prepare(pd.concat([hist, make_day("2026-12-01", orng + down, volume=5000.0, spread=0.02)]))
    f = GapPlay(GapParams(mode="fill")).scan(df, "T", start=DAY)
    assert [x.side for x in f] == ["short"]
    assert abs(f[0].target - df["close"].loc[:"2026-11-30"].iloc[-1]) < 1e-9
    assert GapPlay(GapParams(mode="go")).scan(df, "T", start=DAY) == []


def _random_frame(seed=3, n_days=40):
    rng = np.random.default_rng(seed)
    frames, px = [], 100.0
    for d in pd.bdate_range("2026-09-01", periods=n_days):
        gap = rng.normal(0, 1.5)
        drift = rng.normal(0, 0.02)
        steps = drift + rng.normal(0, 0.08, 390) + np.where(rng.random(390) < 0.02, rng.normal(0, 0.8, 390), 0)
        closes = px + gap + np.cumsum(steps)
        vol = rng.uniform(300, 4000, 390) * rng.uniform(0.5, 3)
        frames.append(make_day(d.date().isoformat(), closes, volume=vol))
        px = float(closes[-1])
    return prepare(pd.concat(frames))


def _r3_strategies():
    loose_tp = TrendPullbackParams(min_rel_volume=0.8, min_trend_adr=0.1)
    loose_gap = dict(min_gap_pct=0.5, min_gap_adr=0.1, min_rel_volume=0.5)
    return [
        TrendPullback(),
        TrendPullback(loose_tp),
        TrendPullback(TrendPullbackParams(min_rel_volume=0.8, min_trend_adr=0.1, min_gap_pct=0.5)),
        GapPlay(GapParams(mode="go", **loose_gap)),
        GapPlay(GapParams(mode="fill", **loose_gap)),
    ]


def test_prefilter_never_changes_results():
    df = _random_frame()
    total = 0
    for strat in _r3_strategies():
        fast = strat.scan(df, "T")
        slow = strat.scan(df, "T", use_prefilter=False)
        assert [(s.timestamp, s.side, s.entry, s.stop, s.target) for s in fast] == [
            (s.timestamp, s.side, s.entry, s.stop, s.target) for s in slow
        ]
        total += len(fast)
    assert total > 0


def test_signals_are_causal():
    """Signal columns at a cutoff are identical whether or not later bars exist."""
    df = _random_frame(seed=5, n_days=25)
    cut = df.index[len(df) - 500]
    for strat in _r3_strategies():
        full = strat.signal_frame(df)
        part = strat.signal_frame(df.loc[:cut])
        cols = [c for c in full.columns if c.startswith(("dc_", "tp_", "gap_"))]
        pd.testing.assert_frame_equal(full.loc[:cut, cols], part[cols], check_freq=False)


def test_daily_context_uses_prior_days_only():
    df = prepare(pd.concat([_wide_history(), _trend_day(+1)]))
    a = add_daily_context(df.copy())
    day = a.loc["2026-12-01"]
    assert day["dc_adr_pct"].nunique() == 1 and day["dc_prev_close"].nunique() == 1
    assert abs(day["dc_prev_close"].iloc[0] - df.loc[:"2026-11-30", "close"].iloc[-1]) < 1e-12
