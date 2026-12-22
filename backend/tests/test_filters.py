import numpy as np
import pandas as pd
import pytest

from daytrader.indicators import prepare
from daytrader.strategies import OpeningRangeBreakout, VWAPReversion
from daytrader.strategies.base import Strategy
from daytrader.strategies.confirm import ConfirmedVWAPReversion
from daytrader.strategies.filters import (
    FilteredStrategy,
    GapFilter,
    RangeExpansionFilter,
    RelVolumeCap,
    SpyTrendFilter,
    StretchCap,
    add_day_range_columns,
    market_columns,
)
from daytrader.strategies.orb_fade import FailedBreakoutFade

from .conftest import history, make_day

DAY = pd.Timestamp("2026-12-01", tz="America/New_York")


def _vwap_long_df(hist):
    flat = [100.0] * 40
    drop = list(np.linspace(100.0, 97.0, 60))
    closes = flat + drop + [97.03]
    opens = flat + [100.0] + drop[:-1] + [96.98]
    return prepare(pd.concat([hist, make_day("2026-12-01", closes, opens=opens, spread=0.01)]))


def _random_walk(seed=3, n=15):
    rng = np.random.default_rng(seed)
    frames = []
    for d in pd.bdate_range("2026-11-02", periods=n):
        steps = rng.normal(0, 0.08, 390) + np.where(rng.random(390) < 0.02, rng.normal(0, 0.8, 390), 0)
        frames.append(make_day(d.date().isoformat(), 100 + np.cumsum(steps), volume=rng.uniform(300, 4000, 390)))
    return prepare(pd.concat([history(end="2026-11-02")] + frames))


def _key(setups):
    return [(s.timestamp, s.side, s.entry, s.stop, s.target, len(s.checks)) for s in setups]


def test_no_filters_is_identical():
    df = _random_walk()
    for base in (VWAPReversion(), OpeningRangeBreakout()):
        assert _key(FilteredStrategy(base, []).scan(df, "T")) == _key(base.scan(df, "T"))
    assert len(VWAPReversion().scan(df, "T")) > 0


def test_filter_adds_checks_to_trail(hist):
    df = _vwap_long_df(hist)
    s = FilteredStrategy(VWAPReversion(), [StretchCap(1000.0), RelVolumeCap(5.0)]).scan(df, "T", start=DAY)
    assert len(s) == 1
    names = [c.name for c in s[0].checks]
    assert names[-2:] == ["stretch_cap", "rel_volume_cap"]
    assert all(c.passed for c in s[0].checks)
    assert s[0].strategy == "vwap_reversion"


def test_failing_filter_blocks_setup(hist):
    df = _vwap_long_df(hist)
    base = VWAPReversion().scan(df, "T", start=DAY)
    stretch = abs(base[0].features["stretch_atr"])
    assert FilteredStrategy(VWAPReversion(), [StretchCap(stretch - 0.01)]).scan(df, "T", start=DAY) == []
    assert len(FilteredStrategy(VWAPReversion(), [StretchCap(stretch + 0.01)]).scan(df, "T", start=DAY)) == 1
    # evaluate() (live path) agrees with scan and prepares missing columns itself
    i = df.index.get_loc(base[0].timestamp)
    f = FilteredStrategy(VWAPReversion(), [RangeExpansionFilter(100.0)])
    s = f.evaluate(df.copy(), i, "T")
    assert s is not None and s.checks[-1].name == "range_vs_adr"


def test_filtered_scan_does_not_mutate_input():
    df = _random_walk()
    cols = list(df.columns)
    FilteredStrategy(VWAPReversion(), [GapFilter(), RangeExpansionFilter()]).scan(df, "T")
    assert list(df.columns) == cols


def test_day_range_columns_are_causal():
    df = _random_walk(n=6)
    full = df.copy()
    add_day_range_columns(full)
    cut = df.iloc[: len(df) - 200].copy()
    add_day_range_columns(cut)
    for c in ("adr", "day_range_adr", "gap_adr"):
        np.testing.assert_allclose(full[c].to_numpy()[: len(cut)], cut[c].to_numpy(), equal_nan=True)
    last = full.iloc[-1]
    today = full[full.index.date == full.index[-1].date()]
    assert last["day_range_adr"] == pytest.approx((today["high"].max() - today["low"].min()) / last["adr"])


def test_spy_trend_filter(hist):
    df = _vwap_long_df(hist)  # long fade
    t = VWAPReversion().scan(df, "T", start=DAY)[0].timestamp
    mk = pd.DataFrame({"mkt_vwap_dev_pct": -0.5, "mkt_ret_since_open_pct": -1.0}, index=df.index)
    blocked = FilteredStrategy(VWAPReversion(), [SpyTrendFilter(0.25, market=mk)]).scan(df, "T", start=DAY)
    assert blocked == []
    mk["mkt_vwap_dev_pct"] = +0.5  # market up, stock down: idiosyncratic, keep
    kept = FilteredStrategy(VWAPReversion(), [SpyTrendFilter(0.25, market=mk)]).scan(df, "T", start=DAY)
    assert [s.timestamp for s in kept] == [t]
    assert kept[0].checks[-1].name == "spy_trend" and kept[0].checks[-1].value == 0.5
    # align mode (breakouts): long requires SPY above VWAP
    aligned = FilteredStrategy(VWAPReversion(), [SpyTrendFilter(mode="align", market=mk)]).scan(df, "T", start=DAY)
    assert len(aligned) == 1


def test_market_columns_same_day_only(hist):
    from daytrader.strategies.filters import join_market

    df = _vwap_long_df(hist)
    m = market_columns(df)
    gap = m.drop(m.index[m.index.date == DAY.date()][:5])  # SPY missing the first 5 minutes today
    out = df.copy()
    join_market(out, gap)
    today = out[out.index.date == DAY.date()]
    assert today["mkt_vwap_dev_pct"].iloc[:5].isna().all()  # never carried over from yesterday


def _confirm_df(hist, bounce: bool):
    flat = [100.0] * 40
    drop = list(np.linspace(100.0, 97.0, 60))
    # signal bar (green), then a pause, then either a push above the signal bar high or a slide
    after = [97.02, 97.0, 97.25, 97.4] if bounce else [97.0, 96.9, 96.8, 96.7]
    closes = flat + drop + [97.03] + after
    opens = flat + [100.0] + drop[:-1] + [96.98] + [97.03] + after[:-1]
    return prepare(pd.concat([hist, make_day("2026-12-01", closes, opens=opens, spread=0.01)]))


def test_confirmation_entry_waits_for_turn(hist):
    df = _confirm_df(hist, bounce=True)
    base = VWAPReversion().scan(df, "T", start=DAY)
    conf = ConfirmedVWAPReversion().scan(df, "T", start=DAY)
    assert len(base) == 1 and len(conf) == 1
    k = df.index.get_loc(base[0].timestamp)
    j = df.index.get_loc(conf[0].timestamp)
    assert j > k and df["close"].iat[j] > df["high"].iat[k]
    assert conf[0].checks[-3].name == "confirmation"
    # live path (evaluate at the confirmation bar) gives the same setup
    s = ConfirmedVWAPReversion().evaluate(df, j, "T")
    assert (s.entry, s.stop, s.target) == (conf[0].entry, conf[0].stop, conf[0].target)
    assert ConfirmedVWAPReversion().scan(_confirm_df(hist, bounce=False), "T", start=DAY) == []


def test_confirmation_scan_matches_evaluate():
    df = _random_walk(seed=5)
    strat = ConfirmedVWAPReversion()
    fast = strat.scan(df, "T")
    slow = Strategy.scan(strat, df, "T", use_prefilter=False)  # generic path: evaluate() at every bar
    assert _key(fast) == _key(slow)
    assert len(fast) > 0


def test_orb_fade(hist):
    # opening range 100..102, a brief close above it, then the first close back inside
    rng_part = list(np.linspace(100.0, 102.0, 15))
    closes = rng_part + [101.9] * 3 + [102.05, 102.1, 102.08, 101.85]
    df = prepare(pd.concat([hist, make_day("2026-12-01", closes, spread=0.02)]))
    s = FailedBreakoutFade().scan(df, "T", start=DAY)
    assert [x.side for x in s] == ["short"]
    assert s[0].target == pytest.approx(101.0) and s[0].stop > 102.1 and s[0].entry == 101.85
    df2 = _random_walk()
    fade = FailedBreakoutFade()
    assert _key(fade.scan(df2, "T")) == _key(fade.scan(df2, "T", use_prefilter=False))
