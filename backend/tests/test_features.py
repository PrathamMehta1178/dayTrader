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
