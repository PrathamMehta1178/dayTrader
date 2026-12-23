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
from functools import lru_cache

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
    exit_kind: str = ""  # where the exit filled: "open" | "close" | "stop" (intraday touch at the stop)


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
            return DailyFill(e, fill, j, adverse_exit(o[j]), "stop", j - e, "open")
        if (long and lo[j] <= stop) or (not long and h[j] >= stop):
            return DailyFill(e, fill, j, adverse_exit(stop), "stop", j - e, "stop")
        held = j - e + 1  # closes held, the entry day counts
        outcome = "rule" if strat.exit_at_close(df, j, e, side) else "time" if held >= strat.max_hold_days else None
        if outcome:
            if j + 1 < n:
                return DailyFill(e, fill, j + 1, adverse_exit(o[j + 1]), outcome, j + 1 - e, "open")
            return DailyFill(e, fill, j, adverse_exit(c[j]), "end", j - e, "close")
    return DailyFill(e, fill, n - 1, adverse_exit(c[n - 1]), "end", n - 1 - e, "close")


def _pnl(side: Side, f: DailyFill) -> float:
    return (f.exit_price - f.entry_price) * (1.0 if side == "long" else -1.0)


def _bps(side: Side, f: DailyFill) -> float:
    """Return on position value (entry price), in basis points."""
    return _pnl(side, f) / f.entry_price * 1e4


def _trade_fields(side: Side, net: DailyFill, gross: DailyFill | str, risk: float, df: pd.DataFrame, entry_kind: str) -> dict:
    g = _pnl(side, gross) / risk if not isinstance(gross, str) else np.nan
    g_bps = _bps(side, gross) if not isinstance(gross, str) else np.nan
    n_r, n_bps = _pnl(side, net) / risk, _bps(side, net)
    return {
        "entry": net.entry_price,
        "entry_day": df.index[net.entry_i],
        "entry_kind": entry_kind,  # "open" (next-open entry) | "close" (market-on-close entry)
        "exit_day": df.index[net.exit_i],
        "exit_kind": net.exit_kind,
        "exit_price": net.exit_price,
        "days_held": net.days_held,
        "net_r": n_r,
        "net_outcome": net.outcome,
        "skip_reason": None,
        "r_multiple": g,
        "cost_r": g - n_r,
        "gross_bps": g_bps,
        "net_bps": n_bps,
        "cost_bps": g_bps - n_bps,
    }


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
    with_bps: bool = False,
) -> float | tuple[float, float]:
    """Mean net R of random entries on signal days drawn from [i, i+window] (never before i).
    With `with_bps`, returns (mean net R, mean net bps of position value)."""
    hi = min(i + window, len(df) - 2)
    if hi < i:
        return (float("nan"), float("nan")) if with_bps else float("nan")
    closes = df["close"].to_numpy(dtype=float)
    sign = 1.0 if side == "long" else -1.0
    out, out_bps = [], []
    for r in rng.integers(i, hi + 1, size=draws):
        risk = risk_frac * closes[r]
        f = simulate_daily(side, int(r), closes[r] - sign * risk, df, strat, slippage_bps)
        if isinstance(f, str):
            continue
        out.append(_pnl(side, f) / risk)
        out_bps.append(_bps(side, f))
    r_mean = float(np.mean(out)) if out else float("nan")
    if with_bps:
        return r_mean, (float(np.mean(out_bps)) if out_bps else float("nan"))
    return r_mean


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
            row |= _trade_fields(side, net, gross, risk, df, "open")
            next_free = net.exit_i  # may re-signal at the close of the exit day
        if baseline_draws:
            row["baseline_net_r"], row["baseline_net_bps"] = random_daily_baseline(
                side, i, risk / closes[i], df, strat, bps, rng, draws=baseline_draws, with_bps=True
            )
        rows.append(row)
    return rows


@lru_cache(maxsize=1024)
def load_daily_frame(symbol: str, start: date, end: date) -> pd.DataFrame:
    """Prepared daily frame (warm-up before `start`, nothing after `end`). Cached per process so a
    batch of experiments loads each symbol once; callers must not modify the returned frame."""
    from ..data.daily import get_daily_bars

    df = get_daily_bars(symbol, start - timedelta(days=WARMUP_CALENDAR_DAYS), end)
    return prepare_daily(df) if len(df) else df


@lru_cache(maxsize=1024)
def load_archive_frame(symbol: str, start: date, end: date) -> pd.DataFrame:
    """Like load_daily_frame, from the pre-dev archive (2016 .. ARCHIVE_END; see data.daily)."""
    from ..data.daily import get_daily_bars_archive

    df = get_daily_bars_archive(symbol, start - timedelta(days=WARMUP_CALENDAR_DAYS), end)
    return prepare_daily(df) if len(df) else df


def build_daily_dataset(
    start: date,
    end: date,
    symbols: list[str],
    strategies: list[DailyStrategy],
    cost: CostModel = DAILY_COST,
    baseline_draws: int = 3,
    progress=None,
    loader=None,
) -> pd.DataFrame:
    loader = loader or load_daily_frame
    rows: list[dict] = []
    for sym in symbols:
        if progress:
            progress(sym)
        df = loader(sym, start, end)
        if df.empty:
            continue
        for strat in strategies:
            rows.extend(daily_rows(sym, df, start, end, strat, cost, baseline_draws, seed=zlib.crc32(sym.encode())))
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(["timestamp", "symbol", "strategy"]).reset_index(drop=True)
    return out


def daily_builder(strategies, loader=None):
    """Experiment.builder for daily strategies (the experiment's cost/dates/symbols are used).
    `loader(symbol, start, end)` -> prepared frame; default load_daily_frame (load_archive_frame for
    the pre-dev archive)."""

    def build(e, workers: int = 1, progress=None) -> pd.DataFrame:
        from .universe import load_universe

        return build_daily_dataset(
            e.start, e.end, e.symbols or load_universe(), strategies(), e.cost, e.baseline_draws, progress, loader
        )

    return build


# ---------------------------------------------------------------------------------------------
# Round 2: market-on-close (MOC) execution for the RSI(2) pullback.
# The decision uses the last 1-minute bar before the close auction (the bar that ends 10 minutes
# before the close, i.e. 15:49-15:50 on a normal day) as a proxy close; the fill is that day's
# official close plus slippage. Minute bars only exist from 2023-11, so this runs on the dev period.
# ---------------------------------------------------------------------------------------------
PROXY_MINUTES_BEFORE_CLOSE = 10


@lru_cache(maxsize=1024)
def close_proxy(symbol: str, start: date, end: date) -> pd.Series:
    """Per session: close of the 1-min bar that ends PROXY_MINUTES_BEFORE_CLOSE before the close."""
    from ..data.calendar import session_closes
    from ..data.historical import get_bars

    closes = session_closes(start, end)
    bars = get_bars(symbol, start, end)
    if bars.empty:
        return pd.Series(dtype=float)
    mins = bars.index.hour * 60 + bars.index.minute
    d = pd.Series(bars.index.date, index=bars.index)
    cutoff = d.map(lambda x: closes[x].hour * 60 + closes[x].minute - PROXY_MINUTES_BEFORE_CLOSE - 1).to_numpy()
    sel = bars[(mins <= cutoff)]
    last = sel.groupby(sel.index.date)["close"].last()
    last.index = pd.DatetimeIndex(pd.to_datetime(last.index)).tz_localize(NY)
    return last


def simulate_daily_moc(side: Side, i: int, stop: float, df: pd.DataFrame, strat, slippage_bps: float) -> DailyFill | str:
    """Entry at the official close of day i (MOC). Then, from day i+1: an open beyond the stop exits at
    the open, an intraday touch exits at the stop; the exit rule is decided at the 15:50 proxy and filled
    at that day's close if `strat.moc_exit`, else decided on the real close and filled next open.
    Time exit after `max_hold_days` closes (same execution as the rule exit)."""
    n = len(df)
    o, h, lo, c = (df[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close"))
    long = side == "long"
    slip = slippage_bps / 1e4
    adverse_exit = (lambda px: px * (1 - slip)) if long else (lambda px: px * (1 + slip))
    raw = c[i]
    fill = raw * (1 + slip) if long else raw * (1 - slip)
    for px in (raw, fill):
        if (long and px <= stop) or (not long and px >= stop):
            return "gapped"
    if i + 1 >= n:
        return "no_next_bar"
    for j in range(i + 1, n):
        if (long and o[j] <= stop) or (not long and o[j] >= stop):
            return DailyFill(i, fill, j, adverse_exit(o[j]), "stop", j - i, "open")
        if (long and lo[j] <= stop) or (not long and h[j] >= stop):
            return DailyFill(i, fill, j, adverse_exit(stop), "stop", j - i, "stop")
        held = j - i
        if strat.moc_exit:
            outcome = "rule" if strat.exit_at_proxy(df, j, side) else "time" if held >= strat.max_hold_days else None
            if outcome:
                return DailyFill(i, fill, j, adverse_exit(c[j]), outcome, j - i, "close")
        else:
            outcome = "rule" if strat.exit_at_close(df, j, i, side) else "time" if held >= strat.max_hold_days else None
            if outcome:
                if j + 1 < n:
                    return DailyFill(i, fill, j + 1, adverse_exit(o[j + 1]), outcome, j + 1 - i, "open")
                return DailyFill(i, fill, j, adverse_exit(c[j]), "end", j - i, "close")
    return DailyFill(i, fill, n - 1, adverse_exit(c[n - 1]), "end", n - 1 - i, "close")


def moc_rows(
    symbol: str, df: pd.DataFrame, start: date, end: date, strat, cost: CostModel = DAILY_COST,
    baseline_draws: int = 3, seed: int = 0,
) -> list[dict]:
    """Like daily_rows, for MOC strategies (df must have add_close_proxy columns). The stop is set
    from the 15:50 proxy price; the baseline draws random MOC entry days in [i, i+20]."""
    rng = np.random.default_rng(seed)
    bps = cost.slippage_bps(None)
    days = df.index.date
    proxy = df["close_p"].to_numpy(dtype=float)
    closes = df["close"].to_numpy(dtype=float)
    rows = []
    last_exit = -1
    for i in range(len(df)):
        if days[i] < start or days[i] > end or i <= last_exit:  # re-entry from the day after an exit
            continue
        side = strat.signal(df, i)
        if side is None:
            continue
        risk = strat.stop_distance(df, i)
        if not np.isfinite(risk) or risk <= 0:
            continue
        sign = 1.0 if side == "long" else -1.0
        stop = proxy[i] - sign * risk
        net = simulate_daily_moc(side, i, stop, df, strat, bps)
        gross = simulate_daily_moc(side, i, stop, df, strat, 0.0)
        row = {
            "symbol": symbol, "strategy": strat.name, "side": side,
            "timestamp": pd.Timestamp(days[i].isoformat() + " 15:50", tz=NY),
            "signal_close": proxy[i], "stop": stop, "risk": risk, "risk_pct": risk / proxy[i] * 100, "slippage_bps": bps,
        }
        if isinstance(net, str):
            row |= {"net_r": np.nan, "net_outcome": None, "skip_reason": net, "r_multiple": np.nan, "cost_r": np.nan}
        else:
            row |= _trade_fields(side, net, gross, risk, df, "close")
            last_exit = net.exit_i
        if baseline_draws:
            hi = min(i + BASELINE_WINDOW, len(df) - 2)
            out, out_bps = [], []
            for r in (rng.integers(i, hi + 1, size=baseline_draws) if hi >= i else []):
                if not np.isfinite(proxy[r]):
                    continue
                rk = risk / proxy[i] * proxy[r]
                f = simulate_daily_moc(side, int(r), proxy[r] - sign * rk, df, strat, bps)
                if not isinstance(f, str):
                    out.append(_pnl(side, f) / rk)
                    out_bps.append(_bps(side, f))
            row["baseline_net_r"] = float(np.mean(out)) if out else np.nan
            row["baseline_net_bps"] = float(np.mean(out_bps)) if out_bps else np.nan
        rows.append(row)
    return rows


@lru_cache(maxsize=1024)
def load_moc_frame(symbol: str, start: date, end: date) -> pd.DataFrame:
    """load_daily_frame plus the 15:50 proxy-close indicators (cached per process)."""
    from ..strategies.daily_swing import add_close_proxy

    df = load_daily_frame(symbol, start, end)
    return add_close_proxy(df, close_proxy(symbol, start, end)) if not df.empty else df


def moc_builder(strategies):
    """Experiment.builder for MOC daily strategies."""

    def build(e, workers: int = 1, progress=None) -> pd.DataFrame:
        from .universe import load_universe

        rows: list[dict] = []
        for sym in e.symbols or load_universe():
            if progress:
                progress(sym)
            df = load_moc_frame(sym, e.start, e.end)
            if df.empty:
                continue
            for strat in strategies():
                rows.extend(moc_rows(sym, df, e.start, e.end, strat, e.cost, e.baseline_draws, seed=zlib.crc32(sym.encode())))
        out = pd.DataFrame(rows)
        if not out.empty:
            out = out.sort_values(["timestamp", "symbol", "strategy"]).reset_index(drop=True)
        return out

    return build
