"""Backtester: replay history through the same strategy code used live, plus pluggable
ML scoring and position sizing, with a realistic fill model and portfolio rules.

Fill model (per setup, independent of the portfolio):
- The signal is the close of bar i. We enter at the OPEN of bar i+1 (same session), plus
  `slippage_bps` against us. The setup's stop and target price levels are kept; risk per
  share is recomputed from the actual fill.
- If bar i+1 opens (or our slipped fill lands) at or beyond the stop or the target, the
  trade is skipped as "gapped": the plan no longer makes sense.
- The exit path comes from `ml.labeling.label_setup` (the same triple-barrier code the
  model is trained on), run on a copy of the setup with entry = our fill. Stop and time
  exits are market orders and get `slippage_bps` against us; target exits are resting
  limits and fill at the level (or the better open on a gap).
- Commission is per share, charged on entry and exit (Alpaca: 0).

Portfolio rules (applied in signal-time order across all symbols):
- One open position per symbol; at most `max_open_positions` at once.
- Once the day's realized P&L reaches -max_daily_loss_pct of start-of-day equity, no new
  trades that day. All positions exit before the session close (label_setup's time exit).
- Equity used for sizing and the daily limit is realized (closed-trade) equity.

No lookahead: setups come from `Strategy.scan` on `prepare()`d bars (causal indicators),
the scorer only sees the Setup (features as of the signal bar), and the fill uses bar i+1.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, replace
from datetime import date, timedelta
from typing import Callable

import numpy as np
import pandas as pd

from .config import get_settings
from .indicators import prepare
from .ml.labeling import label_setup
from .strategies import Setup, Strategy, default_strategies

NY = "America/New_York"
WARMUP_CALENDAR_DAYS = 35

Scorer = Callable[[Setup], float]
Sizer = Callable[[Setup, float], int]

TRADE_COLUMNS = [
    "symbol", "strategy", "side", "signal_time", "entry_time", "entry_price", "stop", "target",
    "exit_time", "exit_price", "shares", "pnl", "r_multiple", "outcome", "bars_held", "score",
]


@dataclass
class BacktestConfig:
    initial_equity: float = 100_000.0
    slippage_bps: float = 2.0
    commission_per_share: float = 0.0
    risk_per_trade_pct: float | None = None  # default: settings.account_risk_per_trade_pct
    max_open_positions: int | None = None  # default: settings.max_open_positions
    max_daily_loss_pct: float | None = None  # default: settings.max_daily_loss_pct
    max_bars: int = 120
    exit_minutes_before_close: int = 5
    # Daily trade budget ("top k per day"). None = unlimited.
    max_trades_per_day: int | None = None
    # How setups compete for slots and the daily budget:
    #   "time":      in time order; setups in the same minute go best-score first (tradable live)
    #   "hindsight": each day keeps only its k best-scored setups, chosen with the whole day's
    #                scores in view. NOT tradable live (you can't see 2pm setups at 10am); it
    #                shows the ceiling for ranking within a day.
    selection: str = "time"

    def resolved(self) -> "BacktestConfig":
        s = get_settings()
        return replace(
            self,
            risk_per_trade_pct=s.account_risk_per_trade_pct if self.risk_per_trade_pct is None else self.risk_per_trade_pct,
            max_open_positions=s.max_open_positions if self.max_open_positions is None else self.max_open_positions,
            max_daily_loss_pct=s.max_daily_loss_pct if self.max_daily_loss_pct is None else self.max_daily_loss_pct,
        )


@dataclass
class Fill:
    """Per-share result of one setup, before portfolio rules and sizing."""

    setup: Setup  # the original signal
    filled: Setup  # copy with entry = actual fill price (stop/target unchanged)
    entry_time: pd.Timestamp
    entry_price: float
    exit_time: pd.Timestamp
    exit_price: float
    outcome: str
    bars_held: int

    @property
    def risk_per_share(self) -> float:
        return self.filled.risk_per_share

    @property
    def pnl_per_share(self) -> float:
        sign = 1.0 if self.setup.side == "long" else -1.0
        return (self.exit_price - self.entry_price) * sign


@dataclass
class BacktestResult:
    trades: pd.DataFrame
    metrics: dict
    skipped: dict[str, int]
    baseline: "BacktestResult | None" = None  # same run without the scorer, when one is given


def simulate_fill(
    setup: Setup,
    df: pd.DataFrame,
    slippage_bps: float = 2.0,
    max_bars: int = 120,
    exit_minutes_before_close: int = 5,
    exit_policy=None,
) -> Fill | str:
    """Simulate entry at the next bar's open and the exit path. Returns a Fill, or a skip
    reason: "no_next_bar", "gapped" or "no_exit_window".

    `exit_policy` (an `exits.ExitPolicy`) replaces the fixed stop/target exit; None (default)
    keeps `label_setup`. With partial exits, `exit_price` is the size-weighted average after
    slippage on market legs."""
    if setup.timestamp not in df.index:
        return "no_next_bar"
    i = df.index.get_loc(setup.timestamp)
    if i + 1 >= len(df) or df.index[i + 1].date() != setup.timestamp.date():
        return "no_next_bar"
    long = setup.side == "long"
    slip = slippage_bps / 1e4
    raw_open = float(df["open"].iat[i + 1])
    fill = raw_open * (1 + slip) if long else raw_open * (1 - slip)
    for px in (raw_open, fill):
        if (long and (px <= setup.stop or px >= setup.target)) or (
            not long and (px >= setup.stop or px <= setup.target)
        ):
            return "gapped"

    filled = replace(setup, entry=fill)
    if exit_policy is not None:
        res = exit_policy.run(filled, df, max_bars=max_bars, exit_minutes_before_close=exit_minutes_before_close)
        if res is None:
            return "no_exit_window"
        last = res.last
        return Fill(
            setup, filled, df.index[i + 1], fill, df.index[last.j], float(res.avg_price(slip, long)),
            res.outcome, last.j - i,
        )
    lab = label_setup(filled, df, max_bars=max_bars, exit_minutes_before_close=exit_minutes_before_close)
    if lab is None:
        return "no_exit_window"
    exit_px = lab.exit_price
    if lab.outcome in ("stop", "time"):  # market orders: slippage against us
        exit_px = exit_px * (1 - slip) if long else exit_px * (1 + slip)
    return Fill(setup, filled, df.index[i + 1], fill, lab.exit_time, float(exit_px), lab.outcome, lab.bars_held)


def fixed_fractional_sizer(risk_pct: float) -> Sizer:
    """shares = floor(equity * risk_pct% / risk_per_share), capped so value <= equity."""

    def size(setup: Setup, equity: float) -> int:
        rps = setup.risk_per_share
        if rps <= 0 or equity <= 0 or setup.entry <= 0:
            return 0
        shares = math.floor(equity * risk_pct / 100 / rps)
        return max(0, min(shares, math.floor(equity / setup.entry)))

    return size


def find_setups(
    frames: dict[str, pd.DataFrame], start: date, end: date, strategies: list[Strategy]
) -> list[Setup]:
    start_ts = pd.Timestamp(start, tz=NY)
    out: list[Setup] = []
    for sym, df in frames.items():
        if df.empty:
            continue
        for strat in strategies:
            out.extend(s for s in strat.scan(df, sym, start=start_ts) if start <= s.timestamp.date() <= end)
    return out


def _simulate_portfolio(
    fills: list[tuple[Setup, Fill | str]],
    cfg: BacktestConfig,
    scorer: Scorer | None,
    min_score: float,
    sizer: Sizer,
) -> tuple[pd.DataFrame, Counter]:
    skipped: Counter = Counter()
    taken: list[dict] = []
    scored = [(s, f, float(scorer(s)) if scorer is not None else float("nan")) for s, f in fills]
    if scorer is not None:
        kept = [x for x in scored if x[2] >= min_score]
        skipped["filtered"] += len(scored) - len(kept)
        scored = kept
    k = cfg.max_trades_per_day
    if k is not None and cfg.selection == "hindsight":
        by_day: dict = {}
        for x in scored:
            by_day.setdefault(x[0].timestamp.date(), []).append(x)
        scored = []
        for day_items in by_day.values():
            day_items.sort(key=lambda x: -x[2] if x[2] == x[2] else 0.0)
            # keep the k best *fillable* setups (an unfillable one doesn't use up budget)
            fillable = [x for x in day_items if not isinstance(x[1], str)]
            scored.extend(fillable[:k])
            skipped["not_top_k"] += len(fillable) - len(fillable[:k])
            for x in day_items:
                if isinstance(x[1], str):
                    skipped[x[1]] += 1
    elif cfg.selection not in ("time", "hindsight"):
        raise ValueError(f"unknown selection {cfg.selection!r}")

    def order_key(x):
        sc = x[2] if x[2] == x[2] else 0.0
        return (x[0].timestamp, -sc, x[0].symbol, x[0].strategy, x[0].side)

    trades_on: Counter = Counter()
    for setup, f, score in sorted(scored, key=order_key):
        if isinstance(f, str):
            skipped[f] += 1
            continue
        t, day = f.entry_time, f.entry_time.date()
        closed = [tr for tr in taken if tr["exit_time"] < t]
        open_ = [tr for tr in taken if tr["exit_time"] >= t]
        equity = cfg.initial_equity + sum(tr["pnl"] for tr in closed)
        day_start = cfg.initial_equity + sum(tr["pnl"] for tr in closed if tr["exit_time"].date() < day)
        day_pnl = sum(tr["pnl"] for tr in closed if tr["exit_time"].date() == day)
        if day_pnl <= -cfg.max_daily_loss_pct / 100 * day_start:
            skipped["daily_loss_limit"] += 1
            continue
        if any(tr["symbol"] == setup.symbol for tr in open_):
            skipped["symbol_busy"] += 1
            continue
        if len(open_) >= cfg.max_open_positions:
            skipped["max_positions"] += 1
            continue
        if k is not None and trades_on[day] >= k:
            skipped["daily_budget"] += 1
            continue
        shares = int(sizer(f.filled, equity))
        if shares <= 0:
            skipped["zero_size"] += 1
            continue
        pnl = f.pnl_per_share * shares - 2 * cfg.commission_per_share * shares
        trades_on[day] += 1
        taken.append(
            {
                "symbol": setup.symbol,
                "strategy": setup.strategy,
                "side": setup.side,
                "signal_time": setup.timestamp,
                "entry_time": f.entry_time,
                "entry_price": f.entry_price,
                "stop": setup.stop,
                "target": setup.target,
                "exit_time": f.exit_time,
                "exit_price": f.exit_price,
                "shares": shares,
                "pnl": pnl,
                "r_multiple": pnl / (shares * f.risk_per_share),
                "outcome": f.outcome,
                "bars_held": f.bars_held,
                "score": score,
            }
        )
    return pd.DataFrame(taken, columns=TRADE_COLUMNS), skipped


def compute_metrics(trades: pd.DataFrame, initial_equity: float, n_days: int) -> dict:
    n = len(trades)
    m: dict = {"trades": n, "trades_per_day": n / n_days if n_days else 0.0}
    if n == 0:
        return m | {
            "win_rate": 0.0, "avg_r": 0.0, "expectancy": 0.0, "total_pnl": 0.0, "total_return_pct": 0.0,
            "max_drawdown_pct": 0.0, "profit_factor": float("nan"),
        }
    pnl = trades["pnl"].to_numpy(dtype=float)
    wins, losses = pnl[pnl > 0].sum(), -pnl[pnl < 0].sum()
    curve = initial_equity + np.cumsum(trades.sort_values("exit_time")["pnl"].to_numpy(dtype=float))
    peaks = np.maximum.accumulate(np.r_[initial_equity, curve])[1:]
    dd = ((peaks - curve) / peaks).max() * 100
    return m | {
        "win_rate": float((pnl > 0).mean()),
        "avg_r": float(trades["r_multiple"].mean()),
        "expectancy": float(pnl.mean()),  # $ per trade
        "total_pnl": float(pnl.sum()),
        "total_return_pct": float(pnl.sum() / initial_equity * 100),
        "max_drawdown_pct": float(max(dd, 0.0)),
        "profit_factor": float(wins / losses) if losses > 0 else float("inf") if wins > 0 else float("nan"),
    }


def _metrics_with_breakdown(trades: pd.DataFrame, initial_equity: float, n_days: int, strategies: list[str]) -> dict:
    m = compute_metrics(trades, initial_equity, n_days)
    m["by_strategy"] = {
        name: compute_metrics(trades[trades["strategy"] == name], initial_equity, n_days) for name in strategies
    }
    return m


def backtest_frames(
    frames: dict[str, pd.DataFrame],
    start: date,
    end: date,
    strategies: list[Strategy] | None = None,
    scorer: Scorer | None = None,
    min_score: float = 0.5,
    sizer: Sizer | None = None,
    config: BacktestConfig | None = None,
    n_days: int | None = None,
) -> BacktestResult:
    """Run the backtest on already-prepared frames (symbol -> prepare()d bars incl. warm-up)."""
    cfg = (config or BacktestConfig()).resolved()
    strategies = strategies if strategies is not None else default_strategies()
    sizer = sizer or fixed_fractional_sizer(cfg.risk_per_trade_pct)
    if n_days is None:
        days = {d for df in frames.values() for d in df.index.date if start <= d <= end}
        n_days = len(days)

    setups = find_setups(frames, start, end, strategies)
    fills = [
        (s, simulate_fill(s, frames[s.symbol], cfg.slippage_bps, cfg.max_bars, cfg.exit_minutes_before_close))
        for s in setups
    ]
    names = [s.name for s in strategies]

    def run(sc: Scorer | None) -> BacktestResult:
        trades, skipped = _simulate_portfolio(fills, cfg, sc, min_score, sizer)
        metrics = _metrics_with_breakdown(trades, cfg.initial_equity, n_days, names)
        metrics["setups"] = len(setups)
        return BacktestResult(trades, metrics, dict(skipped))

    result = run(scorer)
    if scorer is not None:
        result.baseline = run(None)
    return result


def load_frames(symbols: list[str], start: date, end: date, warmup_days: int = WARMUP_CALENDAR_DAYS) -> tuple[dict, int]:
    """Fetch each symbol's full range once (with warm-up before `start`) and prepare once.
    Returns (frames, number of sessions in [start, end])."""
    from .data.calendar import session_closes
    from .data.historical import get_bars

    lo = start - timedelta(days=warmup_days)
    closes = session_closes(lo, end)
    frames = {}
    for sym in symbols:
        bars = get_bars(sym, lo, end, feed="sip")
        if not bars.empty:
            frames[sym] = prepare(bars, closes=closes)
    n_days = sum(1 for d in closes if start <= d <= end)
    return frames, n_days


def run_backtest(
    symbols: list[str] | None,
    start: date,
    end: date,
    strategies: list[Strategy] | None = None,
    scorer: Scorer | None = None,
    min_score: float = 0.5,
    sizer: Sizer | None = None,
    config: BacktestConfig | None = None,
) -> BacktestResult:
    syms = symbols or get_settings().symbols
    frames, n_days = load_frames(syms, start, end)
    return backtest_frames(frames, start, end, strategies, scorer, min_score, sizer, config, n_days=n_days)


def _fmt_row(m: dict) -> list[str]:
    pf = m["profit_factor"]
    return [
        str(m["trades"]),
        f"{m['win_rate'] * 100:.1f}%",
        f"{m['avg_r']:+.3f}",
        f"${m['expectancy']:+,.2f}",
        f"{m['total_return_pct']:+.2f}%",
        f"{m['max_drawdown_pct']:.2f}%",
        "n/a" if pf != pf else ("inf" if pf == float("inf") else f"{pf:.2f}"),
        f"{m['trades_per_day']:.2f}",
    ]


def print_report(res: BacktestResult, console=None) -> None:
    from rich.console import Console
    from rich.table import Table

    console = console or Console()

    def table(title: str, r: BacktestResult) -> Table:
        t = Table(title=title, header_style="bold")
        for col in ("", "trades", "win rate", "avg R", "expectancy", "return", "max DD", "profit factor", "trades/day"):
            t.add_column(col, justify="right" if col else "left")
        t.add_row("all", *_fmt_row(r.metrics), style="bold")
        for name, m in r.metrics["by_strategy"].items():
            t.add_row(name, *_fmt_row(m))
        return t

    console.print(table("Backtest" + (" (ML filtered)" if res.baseline is not None else ""), res))
    if res.baseline is not None:
        console.print(table("Baseline (no ML filter)", res.baseline))
    skips = ", ".join(f"{k}={v}" for k, v in sorted(res.skipped.items())) or "none"
    console.print(f"{res.metrics['setups']} setups found; skipped: {skips}")
