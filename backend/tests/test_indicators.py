import numpy as np
import pandas as pd

from daytrader.indicators import prepare

from .conftest import make_day


def test_no_lookahead(hist):
    rng = np.random.default_rng(0)
    day = make_day("2026-12-01", 100 + np.cumsum(rng.normal(0, 0.05, 390)), volume=rng.uniform(500, 3000, 390))
    df = pd.concat([hist, day])
    full = prepare(df)
    cols = ["vwap", "atr", "rsi", "or_high", "or_low", "rel_volume"]
    for k in (len(hist) + 5, len(hist) + 20, len(hist) + 200):
        part = prepare(df.iloc[:k])
        pd.testing.assert_frame_equal(part[cols], full[cols].iloc[:k])


def test_opening_range_hidden_until_complete(hist):
    df = prepare(pd.concat([hist, make_day("2026-12-01", [100.0])]))
    today = df[df.index.date == pd.Timestamp("2026-12-01").date()]
    assert today["or_high"].iloc[:15].isna().all()
    assert today["or_high"].iloc[15:].notna().all()


def test_relative_volume_doubles_with_double_volume(hist):
    df = prepare(pd.concat([hist, make_day("2026-12-01", [100.0], volume=2000.0)]))
    today = df[df.index.date == pd.Timestamp("2026-12-01").date()]
    assert np.allclose(today["rel_volume"], 2.0)
