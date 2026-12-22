import numpy as np
import pandas as pd
import pytest

from daytrader.indicators import prepare
from daytrader.ml import regime
from daytrader.ml.features import REGIME_FEATURES, add_context_columns, market_frame, setup_features
from daytrader.strategies.base import Setup

from .conftest import make_day


def _bars(seed):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2026-11-02", periods=8)
    return pd.concat([make_day(d.date().isoformat(), 100 + np.cumsum(rng.normal(0, 0.05, 390))) for d in days])


def test_augment_matches_live_feature_path(monkeypatch):
    bars = {"T": _bars(1), "SPY": _bars(2)}
    monkeypatch.setattr(regime, "get_bars", lambda sym, s, e: bars[sym])
    monkeypatch.setattr(regime, "session_closes", lambda s, e: {})
    df = add_context_columns(prepare(bars["T"]))
    spy_df = add_context_columns(prepare(bars["SPY"]))
    mkt = market_frame(prepare(bars["SPY"]))
    rows = []
    setups = []
    for i, (sym, side) in enumerate([("T", "long"), ("T", "short"), ("SPY", "long")]):
        ts = df.index[390 * 7 + 50 + 40 * i]
        s = Setup(sym, "vwap_reversion", side, ts, 100.0, 99.0 if side == "long" else 101.0, 101.0 if side == "long" else 99.0)
        setups.append((s, df if sym == "T" else spy_df))
        rows.append({"symbol": sym, "side": side, "timestamp": ts})
    out = regime.augment(pd.DataFrame(rows), workers=1)
    for (s, frame), (_, r) in zip(setups, out.iterrows()):
        f = setup_features(s, frame, mkt)
        for k in REGIME_FEATURES:
            assert r[f"x_{k}"] == pytest.approx(f[k], nan_ok=True), k
        assert not np.isnan(r["x_adr_pct"])  # SPY as a traded symbol must not be dropped
