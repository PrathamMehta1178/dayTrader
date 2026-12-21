import numpy as np
import pandas as pd
import pytest

from daytrader.backtest import simulate_fill
from daytrader.costs import CostModel, ZERO_COST
from daytrader.indicators import prepare
from daytrader.ml.dataset import build_rows
from daytrader.ml.features import add_context_columns
from daytrader.research.baseline import random_baseline
from daytrader.strategies import OpeningRangeBreakout
from daytrader.strategies.base import Setup

from .conftest import make_day


def test_cost_model():
    c = CostModel(min_bps=2.0, atr_frac=0.1)
    assert c.slippage_bps(0.05) == 2.0  # 0.1 * 5 bps = 0.5 bps < floor
    assert c.slippage_bps(0.5) == pytest.approx(5.0)
    assert c.slippage_bps(float("nan")) == 2.0
    assert ZERO_COST.slippage_bps(1.0) == 0.0


def _orb_frame(hist):
    rng_part = [100.0, 101.0] * 7 + [100.5]
    move = [100.5] * 15 + [101.5 + 0.05 * k for k in range(1, 100)]
    return add_context_columns(prepare(pd.concat([hist, make_day("2026-12-01", rng_part + move, volume=3000.0)])))


def test_net_labels_match_simulate_fill(hist):
    df = _orb_frame(hist)
    cost = CostModel(min_bps=5.0, atr_frac=0.0)
    rows = build_rows("T", df, pd.Timestamp("2026-12-01").date(), None, [OpeningRangeBreakout()], cost)
    assert len(rows) == 1
    r = rows[0]
    s = OpeningRangeBreakout().scan(df, "T", start=pd.Timestamp("2026-12-01", tz="America/New_York"))[0]
    fill = simulate_fill(s, df, slippage_bps=5.0)
    assert r["net_r"] == pytest.approx(fill.pnl_per_share / s.risk_per_share)
    assert r["cost_r"] == pytest.approx(r["r_multiple"] - r["net_r"])
    assert r["net_r"] < r["r_multiple"]  # costs and next-bar entry never help here


def test_zero_cost_net_close_to_gross(hist):
    df = _orb_frame(hist)
    rows = build_rows("T", df, pd.Timestamp("2026-12-01").date(), None, [OpeningRangeBreakout()], ZERO_COST)
    # only difference is entering at the next bar's open instead of the signal close
    assert abs(rows[0]["net_r"] - rows[0]["r_multiple"]) < 0.2


def test_baseline_never_enters_before_signal():
    # Price rockets in the morning then goes flat. A long signal at 12:00 (after the move):
    # random entries *before* the signal would win big; at/after the signal they can only lose costs.
    closes = list(np.linspace(100, 110, 150)) + [110.0] * 240
    df = prepare(make_day("2026-12-01", closes, spread=0.01))
    ts = df.index[150]
    s = Setup("T", "x", "long", ts, 110.0, 109.0, 112.0)
    r = random_baseline(s, df, ZERO_COST, np.random.default_rng(0), draws=20)
    assert r == pytest.approx(0.0, abs=1e-9)
