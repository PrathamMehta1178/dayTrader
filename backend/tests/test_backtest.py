from datetime import date

import pandas as pd
import pytest

from daytrader.backtest import BacktestConfig, backtest_frames, compute_metrics, simulate_fill
from daytrader.indicators import prepare
from daytrader.strategies.base import Setup, Strategy

from .conftest import make_day

DAY = "2026-12-01"
D = date(2026, 12, 1)


class Scripted(Strategy):
    """Fires a predefined setup at given (symbol, bar position)."""

    def __init__(self, name: str, signals: dict[tuple[str, int], tuple]):
        self.name = name
        self.signals = signals

    def evaluate(self, df, i, symbol):
        sig = self.signals.get((symbol, i))
        if sig is None:
            return None
        side, entry, stop, target, feats = sig
        return Setup(symbol, self.name, side, df.index[i], entry, stop, target, features=feats)


def _sig(side="long", entry=100.0, stop=99.0, target=102.0, **feats):
    return (side, entry, stop, target, feats)


def _cfg(**kw):
    base = dict(initial_equity=100_000.0, slippage_bps=0.0, risk_per_trade_pct=0.5, max_open_positions=3, max_daily_loss_pct=2.0)
    return BacktestConfig(**(base | kw))


def _flat(day=DAY):
    return prepare(make_day(day, [100.0]))


def _run(frames, strategies, start=D, end=D, **kw):
    return backtest_frames(frames, start, end, strategies=strategies, **kw)


def test_next_bar_open_entry_with_slippage_and_target_exit():
    closes = [100.0] * 11 + [100.4, 101.0, 101.5, 102.5]
    opens = [100.0] * 11 + [100.2, 100.4, 101.0, 101.5]
    df = prepare(make_day(DAY, closes, opens=opens))
    res = _run({"T": df}, [Scripted("s", {("T", 10): _sig()})], config=_cfg(slippage_bps=10.0))
    t = res.trades.iloc[0]
    fill = 100.2 * 1.001
    assert t["entry_time"] == df.index[11] and t["entry_price"] == pytest.approx(fill)
    assert t["outcome"] == "target" and t["exit_price"] == pytest.approx(102.0)  # limit: no slippage
    shares = int(100_000 * 0.005 // (fill - 99.0))
    assert t["shares"] == shares
    assert t["pnl"] == pytest.approx((102.0 - fill) * shares)
    assert t["r_multiple"] == pytest.approx((102.0 - fill) / (fill - 99.0))


def test_stop_exit_gets_slippage_against():
    closes = [100.0] * 11 + [99.8, 98.8]
    df = prepare(make_day(DAY, closes))
    f = simulate_fill(Setup("T", "s", "long", df.index[10], 100.0, 99.0, 102.0), df, slippage_bps=10.0)
    assert f.outcome == "stop"
    assert f.exit_price == pytest.approx(99.0 * 0.999)
    assert f.entry_price == pytest.approx(100.0 * 1.001)


def test_gap_beyond_stop_skips_trade():
    closes = [100.0] * 11 + [98.5]
    opens = [100.0] * 11 + [98.9]
    df = prepare(make_day(DAY, closes, opens=opens))
    res = _run({"T": df}, [Scripted("s", {("T", 10): _sig()})], config=_cfg())
    assert res.trades.empty and res.skipped == {"gapped": 1}


def test_gap_beyond_target_skips_short():
    closes = [100.0] * 11 + [97.0]
    opens = [100.0] * 11 + [97.9]
    df = prepare(make_day(DAY, closes, opens=opens))
    f = simulate_fill(Setup("T", "s", "short", df.index[10], 100.0, 101.0, 98.0), df)
    assert f == "gapped"


def test_one_position_per_symbol():
    strategies = [Scripted("a", {("T", 10): _sig()}), Scripted("b", {("T", 12): _sig()})]
    res = _run({"T": _flat()}, strategies, config=_cfg())
    assert list(res.trades["strategy"]) == ["a"]
    assert res.skipped == {"symbol_busy": 1}


def test_max_concurrent_positions():
    frames = {s: _flat() for s in ("A", "B", "C")}
    strat = Scripted("s", {("A", 10): _sig(), ("B", 11): _sig(), ("C", 12): _sig()})
    res = _run(frames, [strat], config=_cfg(max_open_positions=2))
    assert sorted(res.trades["symbol"]) == ["A", "B"]
    assert res.skipped == {"max_positions": 1}


def test_daily_loss_limit_stops_new_trades_for_the_day():
    loser = prepare(make_day(DAY, [100.0] * 11 + [99.5, 98.5]))  # stop hit at bar 12
    day2 = "2026-12-02"
    frames = {"L": pd.concat([loser, make_day(day2, [100.0]).pipe(prepare)]), "B": pd.concat([_flat(), _flat(day2)])}
    strat = Scripted("s", {("L", 10): _sig(), ("B", 60): _sig()})
    nxt = Scripted("n", {("B", 390 + 10): _sig()})  # next session
    res = _run(frames, [strat, nxt], end=date(2026, 12, 2), config=_cfg(max_daily_loss_pct=0.4))
    assert list(res.trades["symbol"]) == ["L", "B"]
    assert res.trades.iloc[0]["outcome"] == "stop" and res.trades.iloc[0]["pnl"] == pytest.approx(-500.0)
    assert res.trades.iloc[1]["entry_time"].date() == date(2026, 12, 2)
    assert res.skipped == {"daily_loss_limit": 1}


def test_scorer_filters_and_records_score_with_baseline():
    frames = {"A": _flat(), "B": _flat()}
    strat = Scripted("s", {("A", 10): _sig(q=0.8), ("B", 10): _sig(q=0.2)})
    res = _run(frames, [strat], config=_cfg(), scorer=lambda s: s.features["q"], min_score=0.5)
    assert list(res.trades["symbol"]) == ["A"] and list(res.trades["score"]) == [0.8]
    assert res.skipped == {"filtered": 1}
    assert res.baseline is not None and len(res.baseline.trades) == 2
    assert res.baseline.trades["score"].isna().all()


def test_custom_sizer_is_used():
    res = _run({"A": _flat()}, [Scripted("s", {("A", 10): _sig()})], config=_cfg(), sizer=lambda s, eq: 7)
    assert list(res.trades["shares"]) == [7]


def test_metrics_hand_checked():
    times = pd.date_range("2026-12-01 10:00", periods=4, freq="1h", tz="America/New_York")
    trades = pd.DataFrame(
        {"pnl": [200.0, -100.0, 300.0, -100.0], "r_multiple": [2.0, -1.0, 3.0, -1.0], "exit_time": times}
    )
    m = compute_metrics(trades, initial_equity=10_000.0, n_days=2)
    assert m["trades"] == 4 and m["trades_per_day"] == 2.0
    assert m["win_rate"] == 0.5 and m["avg_r"] == 0.75 and m["expectancy"] == 75.0
    assert m["total_return_pct"] == pytest.approx(3.0)
    assert m["max_drawdown_pct"] == pytest.approx(100 / 10_200 * 100)
    assert m["profit_factor"] == pytest.approx(2.5)


def test_per_strategy_breakdown():
    frames = {"A": _flat(), "B": _flat()}
    res = _run(frames, [Scripted("x", {("A", 10): _sig()}), Scripted("y", {("B", 20): _sig()})], config=_cfg())
    assert res.metrics["trades"] == 2
    assert res.metrics["by_strategy"]["x"]["trades"] == 1 and res.metrics["by_strategy"]["y"]["trades"] == 1


def _four_symbol_day():
    """Four symbols, flat prices; setups at bars 10, 20, 30, 40 with scores 1, 4, 2, 3."""
    frames = {s: _flat() for s in "ABCD"}
    strat = Scripted("s", {("A", 10): _sig(sc=1.0), ("B", 20): _sig(sc=4.0), ("C", 30): _sig(sc=2.0), ("D", 40): _sig(sc=3.0)})
    scorer = lambda s: s.features["sc"]  # noqa: E731
    return frames, strat, scorer


def test_daily_budget_time_mode_takes_first_k():
    frames, strat, scorer = _four_symbol_day()
    res = _run(frames, [strat], scorer=scorer, min_score=-1e9, config=_cfg(max_trades_per_day=2, max_open_positions=4))
    assert list(res.trades["symbol"]) == ["A", "B"]
    assert res.skipped.get("daily_budget") == 2


def test_daily_budget_hindsight_mode_takes_best_k_of_the_day():
    frames, strat, scorer = _four_symbol_day()
    cfg = _cfg(max_trades_per_day=2, max_open_positions=4, selection="hindsight")
    res = _run(frames, [strat], scorer=scorer, min_score=-1e9, config=cfg)
    assert sorted(res.trades["symbol"]) == ["B", "D"]  # scores 4 and 3
    assert res.skipped.get("not_top_k") == 2


def test_same_minute_setups_go_best_score_first():
    frames = {s: _flat() for s in "AB"}
    strat = Scripted("s", {("A", 10): _sig(sc=1.0), ("B", 10): _sig(sc=5.0)})
    res = _run(frames, [strat], scorer=lambda s: s.features["sc"], min_score=-1e9,
               config=_cfg(max_trades_per_day=1, max_open_positions=4))
    assert list(res.trades["symbol"]) == ["B"]


def test_budget_resets_each_day():
    days = ["2026-12-01", "2026-12-02"]
    frames = {s: pd.concat([_flat(d) for d in days]) for s in "AB"}
    strat = Scripted("s", {("A", 10): _sig(), ("B", 20): _sig(), ("A", 400): _sig(), ("B", 410): _sig()})
    res = _run(frames, [strat], start=date(2026, 12, 1), end=date(2026, 12, 2), config=_cfg(max_trades_per_day=1))
    assert len(res.trades) == 2
    assert res.trades["entry_time"].dt.date.nunique() == 2
