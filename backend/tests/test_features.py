import numpy as np
import pandas as pd
import pytest

from daytrader.indicators import prepare
from daytrader.ml.features import FEATURES, add_context_columns, market_frame, setup_features
from daytrader.strategies.base import Setup

from .conftest import make_day


def _two_days():
    rng = np.random.default_rng(1)
    d1 = make_day("2026-11-30", 100 + np.cumsum(rng.normal(0, 0.05, 390)))
    d2 = make_day("2026-12-01", 102 + np.cumsum(rng.normal(0, 0.05, 390)))
    return pd.concat([d1, d2])


def test_context_is_causal():
    df = _two_days()
    full = add_context_columns(prepare(df))
    cols = ["gap_pct", "prior_day_range_pct", "ret_since_open_pct", "dist_from_high_pct", "dist_from_low_pct"]
    for k in (395, 450, 700):
        part = add_context_columns(prepare(df.iloc[:k]))
        pd.testing.assert_frame_equal(part[cols], full[cols].iloc[:k])


def test_gap_and_prior_range():
    d1 = make_day("2026-11-30", [100.0] * 389 + [101.0])
    d2 = make_day("2026-12-01", [103.02], opens=[103.02])
    df = add_context_columns(prepare(pd.concat([d1, d2])))
    today = df[df.index.date == pd.Timestamp("2026-12-01").date()]
    assert today["gap_pct"].iloc[0] == pytest.approx(2.0)
    assert df["gap_pct"].iloc[0] != df["gap_pct"].iloc[0]  # NaN on the first day (no prior session)


def test_setup_features_vector():
    df = add_context_columns(prepare(_two_days()))
    mkt = market_frame(prepare(_two_days()))
    ts = df.index[500]
    s = Setup("T", "orb", "long", ts, 102.0, 101.0, 104.0, features={"rel_volume": 2.0, "risk_pct": 1.0})
    f = setup_features(s, df, mkt)
    assert list(f) == FEATURES
    assert f["rel_volume"] == 2.0 and f["reward_risk"] == pytest.approx(2.0)
    assert f["strategy"] == 0 and f["side"] == 1.0
    assert not np.isnan(f["mkt_rsi"])
    assert np.isnan(f["stretch_atr"])  # ORB has no stretch feature; LightGBM handles NaN


REGIME = ["adr_pct", "range_exhaustion", "trend_day_score", "trend_ret_adr", "time_above_vwap",
          "dist_prior_high_pct", "dist_prior_low_pct", "minutes_to_close", "realized_vol"]


def _many_days(n=8, seed=3):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2026-11-02", periods=n)
    return pd.concat([make_day(d.date().isoformat(), 100 + np.cumsum(rng.normal(0, 0.05, 390))) for d in days])


def test_regime_columns_are_causal():
    df = _many_days()
    full = add_context_columns(prepare(df))
    for k in (390 * 6 + 5, 390 * 6 + 120, 390 * 7 + 300):
        part = add_context_columns(prepare(df.iloc[:k]))
        pd.testing.assert_frame_equal(part[REGIME], full[REGIME].iloc[:k])


def test_regime_values():
    df = add_context_columns(prepare(_many_days()))
    d = df.index.date
    daily = df.groupby(d).agg(h=("high", "max"), l=("low", "min"), c=("close", "last"))
    rng_pct = (daily["h"] - daily["l"]) / daily["c"] * 100
    last_day = df[d == d[-1]]
    assert last_day["adr_pct"].iloc[0] == pytest.approx(rng_pct.iloc[:-1].tail(14).mean())
    assert np.isnan(df["adr_pct"].iloc[0])  # no prior days
    assert ((last_day["time_above_vwap"] >= 0) & (last_day["time_above_vwap"] <= 1)).all()
    assert last_day["minutes_to_close"].iloc[0] == 390
    prev = daily.iloc[-2]
    r = last_day.iloc[100]
    assert r["dist_prior_high_pct"] == pytest.approx((r["close"] - prev["h"]) / r["close"] * 100)
    assert (last_day["range_exhaustion"].diff().dropna() >= -1e-12).all()  # range only grows within a day


def test_regime_features_in_setup_vector():
    df = add_context_columns(prepare(_many_days()))
    mkt = market_frame(prepare(_many_days()))
    ts = df.index[390 * 7 + 200]
    long = setup_features(Setup("T", "vwap_reversion", "long", ts, 100.0, 99.0, 101.0), df, mkt)
    short = setup_features(Setup("T", "vwap_reversion", "short", ts, 100.0, 101.0, 99.0), df, mkt)
    for k in ("adr_pct", "range_exhaustion", "trend_day_score", "time_above_vwap", "minutes_to_close",
              "mkt_realized_vol", "mkt_range_exhaustion"):
        assert not np.isnan(long[k]), k
    assert long["trend_alignment"] == pytest.approx(-short["trend_alignment"])
    assert long["trend_day_score"] == pytest.approx(abs(long["trend_alignment"]))


def test_regime_module_matches_context_columns():
    from daytrader.indicators import add_session_columns, add_vwap
    from daytrader.ml.features import add_regime_columns

    bars = _many_days()
    full = add_context_columns(prepare(bars))
    alt = bars.copy()
    add_session_columns(alt)
    add_vwap(alt)
    add_regime_columns(alt)
    pd.testing.assert_frame_equal(alt[REGIME], full[REGIME])
