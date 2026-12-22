"""R7: candidate grid (ScheduledEntry), fast grid labels, causal grid features."""

import numpy as np
import pandas as pd
import pytest

from daytrader.backtest import simulate_fill
from daytrader.costs import DEFAULT_COST
from daytrader.indicators import prepare
from daytrader.ml.features import add_context_columns, market_frame
from daytrader.ml.grid import R7_FEATURES, add_cross_sectional, expand_sides, symbol_slots
from daytrader.ml.labeling import label_setup
from daytrader.strategies.scheduled import ScheduledEntry, ScheduledParams, add_atr15

from .conftest import make_day

NY = "America/New_York"
GRID = [f"{h:02d}:{m:02d}" for h in range(10, 15) for m in (0, 30)]  # 10:00 .. 14:30


def _random_days(n=16, end="2026-12-01", seed=0, vol=0.08, jump=0.0):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(end=end, periods=n)
    out, px = [], 100.0
    for d in days:
        steps = rng.normal(0, vol, 390)
        closes = px + np.cumsum(steps)
        opens = np.r_[px, closes[:-1]] + (rng.normal(0, jump, 390) * (rng.random(390) < 0.08) if jump else 0.0)
        vol_ = rng.integers(500, 5000, 390).astype(float)
        out.append(make_day(d.date().isoformat(), closes, volume=vol_, spread=0.03, opens=opens))
        px = closes[-1] + rng.normal(0, 0.5)
    return pd.concat(out)


def _prepared(df):
    return add_context_columns(prepare(df))


def test_grid_emits_both_sides_at_grid_times_only():
    df = _prepared(_random_days())
    day = pd.Timestamp("2026-12-01", tz=NY)
    setups = ScheduledEntry().scan(df, "T", start=day)
    times = sorted({s.timestamp.strftime("%H:%M") for s in setups})
    assert times == GRID
    assert len(setups) == 2 * len(GRID)
    for t in GRID:
        pair = [s for s in setups if s.timestamp.strftime("%H:%M") == t]
        assert sorted(s.side for s in pair) == ["long", "short"]
        lo, sh = sorted(pair, key=lambda s: s.side)
        assert lo.entry == sh.entry and lo.risk_per_share == pytest.approx(sh.risk_per_share)
        assert lo.stop < lo.entry < lo.target and sh.target < sh.entry < sh.stop
        assert lo.reward_risk == pytest.approx(2.0) and sh.reward_risk == pytest.approx(2.0)


def test_grid_15min_slots_and_cost_floor():
    df = _prepared(_random_days(vol=0.0005))  # almost flat: ATR tiny, the cost floor binds
    p = ScheduledParams(slot_minutes=15)
    setups = ScheduledEntry(p).scan(df, "T", start=pd.Timestamp("2026-12-01", tz=NY))
    assert len({s.timestamp for s in setups}) == 19  # 10:00..14:30 every 15 min
    for s in setups:
        bps = DEFAULT_COST.slippage_bps(s.features["atr_pct"])
        assert 2 * bps / 1e4 * s.entry / s.risk_per_share <= 0.05 + 1e-9


def test_atr15_is_causal_and_uses_complete_buckets():
    df = prepare(_random_days())
    full = add_atr15(df)
    for k in (len(df) - 390 + 31, len(df) - 200, len(df) - 7):
        part = add_atr15(df.iloc[:k])
        pd.testing.assert_series_equal(part, full.iloc[:k])
    # constant within a bucket: the forming bucket is excluded
    day = full[full.index.date == pd.Timestamp("2026-12-01").date()]
    assert day.iloc[30] == day.iloc[44] and day.iloc[45] != day.iloc[44]


@pytest.mark.parametrize("jump", [0.0, 3.0])
def test_grid_labels_match_simulate_fill(jump):
    df = _prepared(_random_days(vol=0.12, jump=jump, seed=3))
    p = ScheduledParams()
    start = pd.Timestamp("2026-11-20").date()
    end = pd.Timestamp("2026-12-01").date()
    slots = symbol_slots("T", df, start, end, market_frame(df), p)
    ds = expand_sides(add_cross_sectional(slots))
    setups = ScheduledEntry(p).scan(df, "T", start=pd.Timestamp(start, tz=NY))
    assert len(setups) == len(ds)
    by_key = {(r.timestamp, r.side): r for r in ds.itertuples()}
    outcomes = set()
    for s in setups:
        r = by_key[(s.timestamp, s.side)]
        assert r.stop == s.stop and r.target == s.target
        lab = label_setup(s, df, max_bars=p.max_bars)
        assert r.outcome == lab.outcome and r.r_multiple == pytest.approx(lab.r_multiple, abs=1e-12)
        assert r.bars_held == lab.bars_held
        bps = DEFAULT_COST.slippage_bps(s.features.get("atr_pct"))
        fill = simulate_fill(s, df, slippage_bps=bps, max_bars=p.max_bars)
        if isinstance(fill, str):
            assert r.skip_reason == fill and np.isnan(r.net_r)
        else:
            assert pd.isna(r.skip_reason)
            assert r.net_outcome == fill.outcome
            assert r.net_r == pytest.approx(fill.pnl_per_share / s.risk_per_share, abs=1e-12)
        outcomes.add(r.outcome if pd.isna(r.skip_reason) else r.skip_reason)
    if jump:
        assert {"stop", "target", "gapped"} <= outcomes
    else:
        assert {"stop", "target", "time"} <= outcomes


def test_grid_features_causal_including_cross_sectional():
    raw = {"A": _random_days(seed=1), "B": _random_days(seed=2), "C": _random_days(seed=4)}
    start = pd.Timestamp("2026-11-28").date()
    end = pd.Timestamp("2026-12-01").date()
    p = ScheduledParams()
    xcols = [f"x_{f}" for f in R7_FEATURES]

    def build(cut):
        frames = {k: _prepared(v.loc[:cut]) for k, v in raw.items()}
        mkt = market_frame(frames["A"])
        slots = pd.concat([symbol_slots(k, f, start, end, mkt, p) for k, f in frames.items()], ignore_index=True)
        return expand_sides(add_cross_sectional(slots)).set_index(["timestamp", "symbol", "side"]).sort_index()

    full = build(raw["A"].index[-1])
    cut = pd.Timestamp("2026-12-01 12:00", tz=NY)
    part = build(cut)
    assert set(R7_FEATURES) <= {c[2:] for c in full.columns if c.startswith("x_")}
    common = part.index[part.index.get_level_values(0) <= cut]
    assert len(common) > 0
    pd.testing.assert_frame_equal(part.loc[common, xcols], full.loc[common, xcols])
    # cross-sectional ranks really vary across symbols at a minute, and mirror between sides
    t0 = common[0][0]
    snap = full.loc[t0]
    assert snap["x_xs_ret_15"].abs().sum() > 0
    for sym in raw:
        assert snap.loc[(sym, "long"), "x_xs_ret_15"] == pytest.approx(-snap.loc[(sym, "short"), "x_xs_ret_15"])
        assert snap.loc[(sym, "long"), "x_xs_rel_volume"] == snap.loc[(sym, "short"), "x_xs_rel_volume"]
