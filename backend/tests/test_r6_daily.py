from datetime import date

import numpy as np
import pandas as pd
import pytest

from daytrader.research import daily as rd
from daytrader.research.daily import daily_rows, random_daily_baseline, simulate_daily
from daytrader.strategies.daily_swing import (
    BreakoutParams,
    DailyStrategy,
    NDayBreakout,
    RSI2MeanReversion,
    RSI2Params,
    prepare_daily,
)

from .conftest import make_day

NY = "America/New_York"


def daily_frame(closes, opens=None, highs=None, lows=None, start="2024-01-01") -> pd.DataFrame:
    closes = np.asarray(closes, dtype=float)
    idx = pd.bdate_range(start, periods=len(closes)).tz_localize(NY)
    o = np.asarray(opens, dtype=float) if opens is not None else np.r_[closes[0], closes[:-1]]
    h = np.asarray(highs, dtype=float) if highs is not None else np.maximum(o, closes) + 0.5
    lo = np.asarray(lows, dtype=float) if lows is not None else np.minimum(o, closes) - 0.5
    return pd.DataFrame({"open": o, "high": h, "low": lo, "close": closes, "volume": 1e6}, index=idx)


class HoldN(DailyStrategy):
    name = "hold"

    def __init__(self, n=3):
        self.max_hold_days = n

    def signal(self, df, i):
        return "long"

    def stop_distance(self, df, i):
        return 5.0


def _uptrend_with_dip(n=260):
    rng = np.random.default_rng(1)
    c = 100 + np.cumsum(0.3 + rng.normal(0, 1, n))
    c[-6:-3] = c[-7] - np.array([3.0, 6.0, 9.0])  # sharp 3-day pullback -> RSI(2) very low
    return c


def test_indicators_and_signals_are_causal():
    df = daily_frame(_uptrend_with_dip())
    p = prepare_daily(df)
    i = len(df) - 4  # the last dip day
    # scramble everything after day i: nothing at or before i may change
    df2 = df.copy()
    df2.iloc[i + 1 :] = df2.iloc[i + 1 :] * 3.0
    p2 = prepare_daily(df2)
    cols = ["sma5", "sma200", "rsi2", "atr14", "hh20", "ll20"]
    pd.testing.assert_frame_equal(p[cols].iloc[: i + 1], p2[cols].iloc[: i + 1])
    for strat in (RSI2MeanReversion(), RSI2MeanReversion(RSI2Params(side="short")), NDayBreakout(),
                  NDayBreakout(BreakoutParams(side="short"))):
        for k in range(200, i + 1):
            assert strat.signal(p, k) == strat.signal(p2, k)
            assert strat.stop_distance(p, k) == strat.stop_distance(p2, k)
    assert RSI2MeanReversion().signal(p, i) == "long"


def test_entry_is_next_open_with_cost():
    df = daily_frame([100, 101, 102, 103, 104, 105], opens=[100, 100.5, 101.5, 102.5, 103.5, 104.5])
    f = simulate_daily("long", 1, 96.0, df, HoldN(2), slippage_bps=10.0)
    assert f.entry_i == 2
    assert f.entry_price == pytest.approx(101.5 * 1.001)
    # held 2 closes (days 2, 3) -> time exit at the open of day 4, slipped against us
    assert (f.outcome, f.exit_i) == ("time", 4)
    assert f.exit_price == pytest.approx(103.5 * 0.999)


def test_gap_through_stop_exits_at_open():
    # long signal at day 1 close=100, stop 95; day 3 gaps open at 90 (below the stop)
    df = daily_frame([100, 100, 101, 89, 88], opens=[100, 100, 100.5, 90, 89],
                     lows=[99, 99, 100, 88, 87], highs=[101, 101, 102, 91, 90])
    f = simulate_daily("long", 1, 95.0, df, HoldN(10), slippage_bps=5.0)
    assert (f.outcome, f.exit_i) == ("stop", 3)
    assert f.exit_price == pytest.approx(90 * (1 - 5e-4))  # the open, worse than the stop
    # short mirror: gap up through the stop
    df = daily_frame([100, 100, 99, 111], opens=[100, 100, 99.5, 110], highs=[101, 101, 100, 112],
                     lows=[99, 99, 98, 109])
    f = simulate_daily("short", 1, 105.0, df, HoldN(10), slippage_bps=5.0)
    assert (f.outcome, f.exit_i) == ("stop", 3)
    assert f.exit_price == pytest.approx(110 * (1 + 5e-4))


def test_intraday_stop_touch_exits_at_stop_and_gapped_entry_skipped():
    df = daily_frame([100, 100, 101, 97], opens=[100, 100, 100.5, 100], lows=[99, 99, 100, 94])
    f = simulate_daily("long", 1, 95.0, df, HoldN(10), slippage_bps=0.0)
    assert (f.outcome, f.exit_i, f.exit_price) == ("stop", 3, 95.0)
    gapped = daily_frame([100, 100, 90], opens=[100, 100, 94])
    assert simulate_daily("long", 1, 95.0, gapped, HoldN(10), slippage_bps=0.0) == "gapped"


def test_data_end_closes_at_last_close():
    df = daily_frame([100, 100, 101, 102], opens=[100, 100, 100.5, 101.5])
    f = simulate_daily("long", 1, 90.0, df, HoldN(10), slippage_bps=0.0)
    assert (f.outcome, f.exit_i, f.exit_price) == ("end", 3, 102.0)


def test_rows_cost_and_no_overlap():
    df = prepare_daily(daily_frame(np.linspace(100, 130, 40)))
    rows = daily_rows("T", df, df.index[5].date(), df.index[-1].date(), HoldN(3), rd.DAILY_COST, baseline_draws=0)
    traded = [r for r in rows if r["skip_reason"] is None]
    assert traded
    for a, b in zip(traded, traded[1:]):  # one trade at a time per symbol
        assert b["timestamp"].normalize() >= a["exit_day"]
    r = traded[0]
    # gross (zero slippage) minus net equals exactly the two 5 bps legs, in R
    s = 5e-4
    e_raw = r["entry"] / (1 + s)
    exit_raw = df.loc[r["exit_day"], "open"]
    expected_cost = ((exit_raw - e_raw) - (exit_raw * (1 - s) - e_raw * (1 + s))) / r["risk"]
    assert r["cost_r"] == pytest.approx(expected_cost)
    assert r["net_r"] == pytest.approx(r["r_multiple"] - expected_cost)


def test_random_baseline_never_samples_before_the_signal(monkeypatch):
    df = prepare_daily(daily_frame(np.linspace(100, 130, 60)))
    seen = []
    real = rd.simulate_daily

    def spy(side, i, stop, frame, strat, bps):
        seen.append(i)
        return real(side, i, stop, frame, strat, bps)

    monkeypatch.setattr(rd, "simulate_daily", spy)
    rng = np.random.default_rng(0)
    for i in (10, 30, 57):
        seen.clear()
        random_daily_baseline("long", i, 0.05, df, HoldN(3), 5.0, rng, draws=50)
        assert seen and min(seen) >= i and max(seen) <= min(i + rd.BASELINE_WINDOW, len(df) - 2)
    # and data before the signal cannot change it
    df2 = df.copy()
    df2.iloc[:30, :4] = df2.iloc[:30, :4] * 0.5
    a = random_daily_baseline("long", 30, 0.05, df, HoldN(3), 5.0, np.random.default_rng(3), draws=5)
    b = random_daily_baseline("long", 30, 0.05, df2, HoldN(3), 5.0, np.random.default_rng(3), draws=5)
    assert a == pytest.approx(b)


def test_breakout_trailing_exit():
    closes = list(np.linspace(100, 110, 30)) + [125, 128, 130, 122, 115, 110]
    p = prepare_daily(daily_frame(closes))
    s = NDayBreakout(BreakoutParams(trail_atr=1.0))
    i = 30  # the jump to 125 is a new 20-day closing high
    assert s.signal(p, i) == "long"
    f = simulate_daily("long", i, p["close"].iat[i] - s.stop_distance(p, i), p, s, 0.0)
    assert f.outcome in ("rule", "stop") and f.exit_i > i + 1


def test_orb_hold_to_close_has_no_target(hist):
    from daytrader.costs import CostModel
    from daytrader.indicators import prepare
    from daytrader.ml.features import add_context_columns
    from daytrader.research.hold_close import hold_rows

    rng_part = [100.0, 101.0] * 7 + [100.5]
    move = [100.5] * 15 + [101.5 + 0.05 * k for k in range(1, 300)]
    df = add_context_columns(prepare(pd.concat([hist, make_day("2026-12-01", rng_part + move, volume=3000.0)])))
    rows = hold_rows("T", df, date(2026, 12, 1), CostModel(min_bps=2.0, atr_frac=0.0), baseline_draws=2, seed=0)
    assert len(rows) == 1
    r = rows[0]
    assert r["strategy"] == "orb_close" and r["net_outcome"] == "time" and r["outcome"] == "time"
    assert r["net_r"] > 2.0  # ran past the old 2R target
    assert np.isfinite(r["baseline_net_r"])


def test_daily_cache_roundtrip(tmp_path, monkeypatch):
    from daytrader.data import daily as dd

    calls = []
    frame = daily_frame([10.0, 11.0, 12.0], start="2024-01-02")

    def fake_fetch(sym, s, e):
        calls.append((s, e))
        return frame

    monkeypatch.setattr(dd, "_fetch", fake_fetch)
    monkeypatch.setattr(dd, "_cache_path", lambda sym: tmp_path / f"{sym}.parquet")
    a = dd.get_daily_bars("X", date(2024, 1, 1), date(2024, 1, 5))
    b = dd.get_daily_bars("X", date(2024, 1, 2), date(2024, 1, 4))
    assert len(calls) == 1 and len(a) == 3 and len(b) == 3


def test_close_proxy_indicators_match_recompute_and_are_causal():
    from daytrader.strategies.daily_swing import add_close_proxy

    df = prepare_daily(daily_frame(_uptrend_with_dip()))
    proxy = df["close"] * 0.99
    p = add_close_proxy(df, proxy)
    for t in (210, 230, len(df) - 4):
        alt = df.copy()
        alt.iloc[t, alt.columns.get_loc("close")] = proxy.iat[t]
        ref = prepare_daily(alt[["open", "high", "low", "close", "volume"]])
        for a, b in (("sma5_p", "sma5"), ("sma200_p", "sma200"), ("rsi2_p", "rsi2")):
            assert p[a].iat[t] == pytest.approx(ref[b].iat[t])
    # row t never uses the real close of day t or anything later
    df2 = df.copy()
    df2.iloc[230:, df2.columns.get_loc("close")] *= 5
    p2 = add_close_proxy(prepare_daily(df2[["open", "high", "low", "close", "volume"]]), proxy)
    for col in ("sma5_p", "sma200_p", "rsi2_p", "atr14_prev"):
        assert p[col].iat[230] == pytest.approx(p2[col].iat[230])


def test_moc_entry_at_close_and_moc_exit():
    from daytrader.research.daily import simulate_daily_moc
    from daytrader.strategies.daily_swing import RSI2MeanReversionMOC

    df = daily_frame([100, 100, 101, 103, 104], opens=[100, 100, 100.5, 101.5, 103.5])
    df["close_p"] = df["close"]
    df["sma5_p"] = [np.nan, np.nan, 102.0, 102.0, 102.0]  # proxy close 103 > 102 on day 3
    s = RSI2MeanReversionMOC(moc_exit=True)
    f = simulate_daily_moc("long", 1, 95.0, df, s, 10.0)
    assert f.entry_i == 1 and f.entry_price == pytest.approx(100 * 1.001)
    assert (f.outcome, f.exit_i) == ("rule", 3) and f.exit_price == pytest.approx(103 * 0.999)
    # overnight gap through the stop after an MOC entry exits at the open
    g = daily_frame([100, 100, 90], opens=[100, 100, 91], lows=[99, 99, 89])
    g["close_p"], g["sma5_p"] = g["close"], np.nan
    f = simulate_daily_moc("long", 1, 95.0, g, s, 0.0)
    assert (f.outcome, f.exit_i, f.exit_price) == ("stop", 2, 91.0)
