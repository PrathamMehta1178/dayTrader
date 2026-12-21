import pandas as pd

from daytrader.indicators import prepare
from daytrader.ml.dataset import build_rows, feature_matrix
from daytrader.ml.features import FEATURES, add_context_columns, market_frame
from daytrader.strategies import OpeningRangeBreakout

from .conftest import make_day


def test_build_rows_from_orb_day(hist):
    rng_part = [100.0, 101.0] * 7 + [100.5]
    move = [100.5] * 15 + [101.5 + 0.05 * k for k in range(1, 100)]
    day = make_day("2026-12-01", rng_part + move, volume=3000.0)
    df = add_context_columns(prepare(pd.concat([hist, day])))
    mkt = market_frame(df)
    rows = build_rows("T", df, pd.Timestamp("2026-12-01").date(), mkt, [OpeningRangeBreakout()])
    assert len(rows) == 1
    r = rows[0]
    assert r["outcome"] == "target" and r["hit_target"] == 1
    ds = pd.DataFrame(rows)
    X = feature_matrix(ds)
    assert list(X.columns) == FEATURES and len(X) == 1
