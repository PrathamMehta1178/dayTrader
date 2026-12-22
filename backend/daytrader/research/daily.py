"""Daily-bar (swing) research harness for R6: overnight-aware fills, costs, clean baseline.

Fill model (per signal, conservative, mirrors the intraday conventions in backtest.py):
- Signal at the close of day i (rows <= i). Entry at the OPEN of day i+1, plus slippage against us.
  The stop LEVEL is fixed at signal time (close_i -/+ stop_distance); R = that planned risk per share.
- If day i+1 opens (or the slipped fill lands) at or beyond the stop, the trade is skipped ("gapped").
- Each later day: an open beyond the stop exits AT THE OPEN (overnight gap through the stop, worse
  than the stop); otherwise a low/high touching the stop exits at the stop. On the entry day only the
  intraday touch is possible (the open is our fill).
- Rule and time exits are decided at a close and executed at the next open. If the data ends first
  (end of the dev period), the trade is closed at the last close ("end").
- Every exit is a market order and pays slippage; there are no resting targets.
- One open trade per symbol per strategy: a new signal is only taken after the previous trade's exit.

Costs: `DAILY_COST` = 5 bps per side, flat (conservative for these liquid names: ~2-3x a typical
half-spread; the intraday model's 10%-of-1-min-ATR term has no daily equivalent and is dropped).

Clean random baseline: for every real signal on day i, `draws` random signal days drawn uniformly from
[i, i+20] sessions of the same symbol (at or after the signal, never before), same side, same stop
as a fraction of price, same exit rule and max hold, same fills and costs. The random trade only uses
data up to its own signal day to set its entry and stop.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd

from ..costs import CostModel
from ..strategies.base import Side
from ..strategies.daily_swing import DailyStrategy, prepare_daily

NY = "America/New_York"
DAILY_COST = CostModel(min_bps=5.0, atr_frac=0.0)
WARMUP_CALENDAR_DAYS = 460  # > 300 sessions before the start, enough for the 200-day SMA
BASELINE_WINDOW = 20


@dataclass
class DailyFill:
    entry_i: int
    entry_price: float
    exit_i: int
    exit_price: float
    outcome: str  # stop | rule | time | end
    days_held: int  # sessions from entry day to exit day, inclusive of neither open nor close subtlety


def simulate_daily(
    side: Side,
    i: int,
    stop: float,
    df: pd.DataFrame,
    strat: DailyStrategy,
    slippage_bps: float,
) -> DailyFill | str:
    """Next-open entry after a signal at the close of row i, then the exit path. Returns a
    DailyFill or a skip reason ("no_next_bar", "gapped")."""
    n = len(df)
    if i + 1 >= n:
        return "no_next_bar"
    o, h, lo, c = (df[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close"))
    long = side == "long"
    slip = slippage_bps / 1e4
    adverse_exit = (lambda px: px * (1 - slip)) if long else (lambda px: px * (1 + slip))
    raw = o[i + 1]
    fill = raw * (1 + slip) if long else raw * (1 - slip)
    for px in (raw, fill):
        if (long and px <= stop) or (not long and px >= stop):
            return "gapped"
    e = i + 1
    for j in range(e, n):
        if j > e and ((long and o[j] <= stop) or (not long and o[j] >= stop)):
            return DailyFill(e, fill, j, adverse_exit(o[j]), "stop", j - e)
        if (long and lo[j] <= stop) or (not long and h[j] >= stop):
            return DailyFill(e, fill, j, adverse_exit(stop), "stop", j - e)
        held = j - e + 1  # closes held, the entry day counts
        outcome = "rule" if strat.exit_at_close(df, j, e, side) else "time" if held >= strat.max_hold_days else None
        if outcome:
            if j + 1 < n:
                return DailyFill(e, fill, j + 1, adverse_exit(o[j + 1]), outcome, j + 1 - e)
            return DailyFill(e, fill, j, adverse_exit(c[j]), "end", j - e)
    return DailyFill(e, fill, n - 1, adverse_exit(c[n - 1]), "end", n - 1 - e)


def _pnl(side: Side, f: DailyFill) -> float:
    return (f.exit_price - f.entry_price) * (1.0 if side == "long" else -1.0)


def random_daily_baseline(
    side: Side,
    i: int,
    risk_frac: float,
    df: pd.DataFrame,
    strat: DailyStrategy,
    slippage_bps: float,
    rng: np.random.Generator,
    draws: int = 3,
    window: int = BASELINE_WINDOW,
) -> float:
    """Mean net R of random entries on signal days drawn from [i, i+window] (never before i)."""
    hi = min(i + window, len(df) - 2)
    if hi < i:
        return float("nan")
    closes = df["close"].to_numpy(dtype=float)
    sign = 1.0 if side == "long" else -1.0
    out = []
    for r in rng.integers(i, hi + 1, size=draws):
        risk = risk_frac * closes[r]
        f = simulate_daily(side, int(r), closes[r] - sign * risk, df, strat, slippage_bps)
        if isinstance(f, str):
            continue
        out.append(_pnl(side, f) / risk)
    return float(np.mean(out)) if out else float("nan")


def daily_rows(
    symbol: str,
    df: pd.DataFrame,
    start: date,
    end: date,
    strat: DailyStrategy,
    cost: CostModel = DAILY_COST,
    baseline_draws: int = 3,
    seed: int = 0,
) -> list[dict]:
    """One row per signal in [start, end] for a prepared daily frame (which must not contain data
    after `end`: open trades are closed at the last close)."""
    rng = np.random.default_rng(seed)
    bps = cost.slippage_bps(None)
    days = df.index.date
    closes = df["close"].to_numpy(dtype=float)
    rows = []
    next_free = 0
    for i in range(len(df)):
        if days[i] < start or days[i] > end or i < next_free:
            continue
        side = strat.signal(df, i)
        if side is None:
            continue
        risk = strat.stop_distance(df, i)
        if not np.isfinite(risk) or risk <= 0:
            continue
        sign = 1.0 if side == "long" else -1.0
        stop = closes[i] - sign * risk
        net = simulate_daily(side, i, stop, df, strat, bps)
        gross = simulate_daily(side, i, stop, df, strat, 0.0)
        row = {
            "symbol": symbol,
            "strategy": strat.name,
            "side": side,
            "timestamp": pd.Timestamp(days[i].isoformat() + " 16:00", tz=NY),
            "signal_close": closes[i],
            "stop": stop,
            "risk": risk,
            "risk_pct": risk / closes[i] * 100,
            "slippage_bps": bps,
        }
        if isinstance(net, str):
            row |= {"net_r": np.nan, "net_outcome": None, "skip_reason": net, "r_multiple": np.nan, "cost_r": np.nan}
        else:
            g = _pnl(side, gross) / risk if not isinstance(gross, str) else np.nan
            n_r = _pnl(side, net) / risk
            row |= {
                "entry": net.entry_price,
                "entry_day": df.index[net.entry_i],
                "exit_day": df.index[net.exit_i],
                "days_held": net.days_held,
                "net_r": n_r,
                "net_outcome": net.outcome,
                "skip_reason": None,
                "r_multiple": g,
                "cost_r": g - n_r,
            }
            next_free = net.exit_i  # may re-signal at the close of the exit day
        if baseline_draws:
            row["baseline_net_r"] = random_daily_baseline(
                side, i, risk / closes[i], df, strat, bps, rng, draws=baseline_draws
            )
        rows.append(row)
    return rows


def load_daily_frame(symbol: str, start: date, end: date) -> pd.DataFrame:
    from ..data.daily import get_daily_bars

    df = get_daily_bars(symbol, start - timedelta(days=WARMUP_CALENDAR_DAYS), end)
    return prepare_daily(df) if len(df) else df


def build_daily_dataset(
    start: date,
    end: date,
    symbols: list[str],
    strategies: list[DailyStrategy],
    cost: CostModel = DAILY_COST,
    baseline_draws: int = 3,
    progress=None,
) -> pd.DataFrame:
    rows: list[dict] = []
    for sym in symbols:
        if progress:
            progress(sym)
        df = load_daily_frame(sym, start, end)
        if df.empty:
            continue
        for strat in strategies:
            rows.extend(daily_rows(sym, df, start, end, strat, cost, baseline_draws, seed=zlib.crc32(sym.encode())))
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(["timestamp", "symbol", "strategy"]).reset_index(drop=True)
    return out


def daily_builder(strategies):
    """Experiment.builder for daily strategies (the experiment's cost/dates/symbols are used)."""

    def build(e, workers: int = 1, progress=None) -> pd.DataFrame:
        from .universe import load_universe

        return build_daily_dataset(
            e.start, e.end, e.symbols or load_universe(), strategies(), e.cost, e.baseline_draws, progress
        )

    return build
