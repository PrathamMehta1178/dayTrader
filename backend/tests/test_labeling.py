import pandas as pd
import pytest

from daytrader.indicators import prepare
from daytrader.ml.labeling import label_setup, label_setups
from daytrader.strategies.base import Setup

from .conftest import make_day


def _df(closes, opens=None, spread=0.05):
    return prepare(make_day("2026-12-01", closes, opens=opens, spread=spread))


def _setup(df, side="long", entry=100.0, stop=99.0, target=102.0, at=10):
    return Setup("T", "test", side, df.index[at], entry, stop, target, features={"x": 1.0})


def test_long_hits_target():
    df = _df([100.0] * 11 + [100.5, 101.0, 101.5, 102.5])
    lab = label_setup(_setup(df), df)
    assert lab.outcome == "target" and lab.exit_price == 102.0 and lab.r_multiple == pytest.approx(2.0)
    assert lab.bars_held == 4


def test_long_hits_stop():
    df = _df([100.0] * 11 + [99.5, 98.8])
    lab = label_setup(_setup(df), df)
    assert lab.outcome == "stop" and lab.r_multiple == pytest.approx(-1.0)


def test_same_bar_both_barriers_counts_as_stop():
    df = _df([100.0] * 11 + [100.0], spread=2.5)  # bar 11 range 97.5-102.5
    lab = label_setup(_setup(df), df)
    assert lab.outcome == "stop"


def test_gap_through_stop_exits_at_open():
    closes = [100.0] * 11 + [97.0]
    opens = [100.0] * 11 + [97.5]
    df = _df(closes, opens=opens)
    lab = label_setup(_setup(df), df)
    assert lab.outcome == "stop" and lab.exit_price == 97.5 and lab.r_multiple == pytest.approx(-2.5)


def test_short_hits_target():
    df = _df([100.0] * 11 + [99.0, 97.9])
    lab = label_setup(_setup(df, side="short", stop=101.0, target=98.0), df)
    assert lab.outcome == "target" and lab.r_multiple == pytest.approx(2.0)


def test_time_exit_when_nothing_hits():
    df = _df([100.0] * 390)
    lab = label_setup(_setup(df), df, max_bars=30)
    assert lab.outcome == "time" and lab.bars_held == 30 and lab.r_multiple == pytest.approx(0.0)


def test_time_exit_before_close():
    df = _df([100.0] * 390)
    lab = label_setup(_setup(df, at=370), df, max_bars=120, exit_minutes_before_close=5)
    assert lab.outcome == "time"
    assert lab.exit_time.strftime("%H:%M") == "15:54"


def test_label_setups_frame():
    df = _df([100.0] * 11 + [100.5, 101.0, 101.5, 102.5])
    out = label_setups([_setup(df)], df)
    assert list(out["hit_target"]) == [1]
    assert "f_x" in out.columns
