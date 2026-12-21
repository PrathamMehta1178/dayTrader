import numpy as np
import pandas as pd

from daytrader.indicators import prepare
from daytrader.strategies import OpeningRangeBreakout, VWAPReversion

from .conftest import make_day

DAY = pd.Timestamp("2026-12-01", tz="America/New_York")


def _orb_day(direction: int, volume: float) -> pd.DataFrame:
    # Opening range oscillates 100..101, then holds 100.5, then breaks out at minute 30.
    rng_part = [100.0, 101.0] * 7 + [100.5]
    hold = [100.5] * 15
    move = [100.5 + direction * 1.0 + direction * 0.01 * k for k in range(1, 60)]
    return make_day("2026-12-01", rng_part + hold + move, volume=volume)


def test_orb_long_fires_with_volume(hist):
    df = prepare(pd.concat([hist, _orb_day(+1, 3000.0)]))
    setups = OpeningRangeBreakout().scan(df, "TEST", start=DAY)
    assert len(setups) == 1
    s = setups[0]
    assert s.side == "long" and s.timestamp.strftime("%H:%M") == "10:00"
    assert s.stop < s.entry < s.target
    assert abs(s.reward_risk - 2.0) < 1e-9
    assert all(c.passed for c in s.checks)
    assert {c.name for c in s.checks} >= {"breakout", "relative_volume", "vwap_side", "range_width"}


def test_orb_short(hist):
    df = prepare(pd.concat([hist, _orb_day(-1, 3000.0)]))
    setups = OpeningRangeBreakout().scan(df, "TEST", start=DAY)
    assert [s.side for s in setups] == ["short"]
    assert setups[0].target < setups[0].entry < setups[0].stop


def test_orb_blocked_without_volume(hist):
    df = prepare(pd.concat([hist, _orb_day(+1, 1000.0)]))
    assert OpeningRangeBreakout().scan(df, "TEST", start=DAY) == []


def test_vwap_reversion_long(hist):
    flat = [100.0] * 40
    drop = list(np.linspace(100.0, 97.0, 60))
    closes = flat + drop + [97.03]
    opens = flat + [100.0] + drop[:-1] + [96.98]
    df = prepare(pd.concat([hist, make_day("2026-12-01", closes, opens=opens, spread=0.01)]))
    setups = VWAPReversion().scan(df, "TEST", start=DAY)
    assert len(setups) == 1
    s = setups[0]
    assert s.side == "long" and s.stop < s.entry < s.target
    assert s.reward_risk >= 1.5
    assert s.features["stretch_atr"] < -3
