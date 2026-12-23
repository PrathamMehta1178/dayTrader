from datetime import date

import numpy as np
import pandas as pd
import pytest

from daytrader.research import daily as rd
from daytrader.research import r6b
from daytrader.research.daily import daily_rows, random_daily_baseline, simulate_daily, simulate_daily_moc
from daytrader.strategies.daily_swing import RSI2MeanReversionMOC, prepare_daily

from .test_r6_daily import HoldN, daily_frame

NY = "America/New_York"


def test_exit_kinds():
    df = daily_frame([100, 101, 102, 103, 104, 105], opens=[100, 100.5, 101.5, 102.5, 103.5, 104.5])
    assert simulate_daily("long", 1, 96.0, df, HoldN(2), 0.0).exit_kind == "open"  # time exit, next open
    gap = daily_frame([100, 100, 101, 89, 88], opens=[100, 100, 100.5, 90, 89], lows=[99, 99, 100, 88, 87])
    assert simulate_daily("long", 1, 95.0, gap, HoldN(10), 0.0).exit_kind == "open"  # gap through stop
    touch = daily_frame([100, 100, 101, 97], opens=[100, 100, 100.5, 100], lows=[99, 99, 100, 94])
    assert simulate_daily("long", 1, 95.0, touch, HoldN(10), 0.0).exit_kind == "stop"
    end = daily_frame([100, 100, 101, 102], opens=[100, 100, 100.5, 101.5])
    assert simulate_daily("long", 1, 90.0, end, HoldN(10), 0.0).exit_kind == "close"
    m = daily_frame([100, 100, 101, 103, 104], opens=[100, 100, 100.5, 101.5, 103.5])
    m["close_p"] = m["close"]
    m["sma5_p"] = [np.nan, np.nan, 102.0, 102.0, 102.0]
    assert simulate_daily_moc("long", 1, 95.0, m, RSI2MeanReversionMOC(moc_exit=True), 0.0).exit_kind == "close"


def test_rows_bps_fields():
    df = prepare_daily(daily_frame(np.linspace(100, 130, 40)))
    rows = daily_rows("T", df, df.index[5].date(), df.index[-1].date(), HoldN(3), rd.DAILY_COST, baseline_draws=3)
    r = next(x for x in rows if x["skip_reason"] is None)
    assert r["entry_kind"] == "open" and r["exit_kind"] == "open"
    assert r["net_bps"] == pytest.approx((r["exit_price"] - r["entry"]) / r["entry"] * 1e4)
    # bps and R describe the same trade: net R x risk / entry == net bps
    assert r["net_r"] * r["risk"] / r["entry"] * 1e4 == pytest.approx(r["net_bps"])
    assert r["cost_bps"] == pytest.approx(r["gross_bps"] - r["net_bps"])
    assert 9.0 < r["cost_bps"] < 11.0  # two 5 bps legs
    assert np.isfinite(r["baseline_net_bps"])


def test_random_baseline_bps_matches_r_version():
    df = prepare_daily(daily_frame(np.linspace(100, 130, 60)))
    a = random_daily_baseline("long", 10, 0.05, df, HoldN(3), 5.0, np.random.default_rng(0), draws=5)
    b, bps = random_daily_baseline("long", 10, 0.05, df, HoldN(3), 5.0, np.random.default_rng(0), draws=5, with_bps=True)
    assert a == b and bps > 0  # rising prices


def test_beta_series_is_causal_and_correct():
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2024-01-01", periods=300).tz_localize(NY)
    m = pd.Series(100 * np.cumprod(1 + rng.normal(0, 0.01, 300)), index=idx)
    s = pd.Series(50 * np.cumprod(1 + 2 * m.pct_change().fillna(0).to_numpy()), index=idx)
    b = r6b.beta_series(s, m)
    assert np.isnan(b.iloc[100]) and b.iloc[-1] == pytest.approx(2.0)
    s2 = s.copy()
    s2.iloc[250:] *= 3  # a shock from day 250 on cannot affect beta on days <= 250 (uses t-1)
    b2 = r6b.beta_series(s2, m)
    pd.testing.assert_series_equal(b.iloc[:251], b2.iloc[:251])


def _frames():
    idx = pd.bdate_range("2024-01-01", periods=6).tz_localize(NY)
    spy = pd.DataFrame({"open": [100, 101, 102, 103, 104, 105.0], "close": [100.5, 101.5, 102.5, 103.5, 104.5, 105.5],
                        "high": 110.0, "low": 90.0, "volume": 1.0}, index=idx)
    stk = spy.copy()
    return idx, {"SPY": spy, "X": stk}


def _trade(idx, entry_i, entry_kind, exit_i, exit_kind, net_bps, stop=1.0):
    return {"symbol": "X", "side": "long", "timestamp": idx[entry_i] + pd.Timedelta(hours=15, minutes=50),
            "entry_day": idx[entry_i], "entry_kind": entry_kind, "exit_day": idx[exit_i], "exit_kind": exit_kind,
            "net_r": net_bps / 500, "net_bps": net_bps, "risk": 5.0, "entry": 100.0, "stop": stop}


def test_market_returns_use_the_same_window():
    idx, frames = _frames()
    ds = pd.DataFrame([_trade(idx, 1, "close", 3, "open", 100.0), _trade(idx, 1, "open", 2, "close", 50.0)])
    out = r6b.add_market_returns(ds, frames)
    assert out["mkt_bps"].iloc[0] == pytest.approx((103 / 101.5 - 1) * 1e4)  # close day 1 -> open day 3
    assert out["mkt_bps"].iloc[1] == pytest.approx((102.5 / 101 - 1) * 1e4)  # open day 1 -> close day 2
    assert out["excess_bps"].iloc[0] == pytest.approx(100 - out["mkt_bps"].iloc[0])
    # no beta history: beta defaults to 1, so both excess measures agree; excess R uses risk/entry
    assert out["excess_beta_bps"].iloc[0] == pytest.approx(out["excess_bps"].iloc[0])
    assert out["excess_r"].iloc[0] == pytest.approx(out["excess_beta_bps"].iloc[0] / 1e4 / 0.05)


def test_market_return_at_intraday_stop_uses_the_touch_minute():
    idx, frames = _frames()
    day = idx[3]
    mins = pd.date_range(day + pd.Timedelta(hours=9, minutes=30), periods=4, freq="1min")
    stock_bars = pd.DataFrame({"open": 100.0, "high": 100.0, "low": [99, 98, 94, 93.0], "close": 99.0}, index=mins)
    spy_bars = pd.DataFrame({"open": 103.0, "high": 104.0, "low": 102.0, "close": [103.1, 103.2, 103.3, 103.4]}, index=mins)

    def loader(sym, d):
        assert d == day.date()
        return stock_bars if sym == "X" else spy_bars

    ds = pd.DataFrame([_trade(idx, 1, "close", 3, "stop", -500.0, stop=95.0)])
    out = r6b.add_market_returns(ds, frames, minute_loader=loader)
    assert out["mkt_bps"].iloc[0] == pytest.approx((103.3 / 101.5 - 1) * 1e4)  # third minute: low 94 <= 95
    assert not out["mkt_approx"].iloc[0]
    no_min = r6b.add_market_returns(ds, frames)  # archive: no minute data -> SPY close, flagged
    assert no_min["mkt_bps"].iloc[0] == pytest.approx((103.5 / 101.5 - 1) * 1e4) and no_min["mkt_approx"].iloc[0]


def test_stat_week_ci_and_months():
    idx = pd.bdate_range("2024-01-01", periods=60).tz_localize(NY)
    rng = np.random.default_rng(1)
    ds = pd.DataFrame({"timestamp": idx, "x": rng.normal(1.0, 1.0, 60)})
    s = r6b.stat(ds, "x")
    assert s["n"] == 60 and s["lo"] < s["avg"] < s["hi"] and s["wlo"] < s["avg"] < s["whi"]
    assert r6b.months_positive(ds, "x") == "3/3"
    assert set(r6b.by_half(ds, "x")) == {"2024H1"}


def test_terciles_and_start_stats_use_only_past_data():
    v = pd.Series({"a": 1.0, "b": 2.0, "c": 3.0, "d": np.nan, "e": 4.0, "f": 5.0, "g": 6.0})
    t = r6b.terciles(v)
    assert t["d"] == "young" and t["a"] == "low" and t["g"] == "high"
    idx = pd.bdate_range("2023-01-02", periods=400).tz_localize(NY)
    f = pd.DataFrame({"close": np.linspace(10, 50, 400), "volume": 1e6}, index=idx)
    st = r6b.start_of_period_stats({"X": f}, date(2023, 12, 29), lookback=200)
    f2 = f.copy()
    f2.loc[f2.index > pd.Timestamp("2023-12-29", tz=NY), "close"] = 1.0  # the future must not matter
    st2 = r6b.start_of_period_stats({"X": f2}, date(2023, 12, 29), lookback=200)
    pd.testing.assert_frame_equal(st, st2)
    assert st.loc["X", "ret"] > 0


def test_archive_never_serves_dev_or_holdout(tmp_path, monkeypatch):
    from daytrader.data import daily as dd

    with pytest.raises(ValueError):
        dd.get_daily_bars_archive("SPY", date(2020, 1, 1), date(2024, 1, 2))
    idx = pd.bdate_range("2023-12-20", "2024-01-05").tz_localize(NY)
    fake = pd.DataFrame({c: 1.0 for c in ("open", "high", "low", "close", "volume")}, index=idx)
    monkeypatch.setattr(dd, "_fetch", lambda s, a, b: fake)
    monkeypatch.setattr(dd, "_archive_path", lambda s: tmp_path / f"{s}.parquet")
    df = dd.get_daily_bars_archive("SPY", date(2023, 12, 1), date(2023, 12, 29))
    assert df.index.max() <= pd.Timestamp("2023-12-29", tz=NY)
    assert pd.read_parquet(tmp_path / "SPY.parquet").index.max() <= pd.Timestamp("2023-12-29", tz=NY)


def test_r6b_registry():
    from daytrader.research import exp_r6b as X
    from daytrader.research.experiments import REGISTRY
    from daytrader.research.report import HOLDOUT_START

    assert len(X.ALL) == 14 and all(n in REGISTRY for n in X.ALL)
    for n in X.ALL:
        assert REGISTRY[n].end < HOLDOUT_START
    assert X.MAIN in X.ALL
