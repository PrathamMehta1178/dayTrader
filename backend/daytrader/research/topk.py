"""Top-k-per-day comparison.

Trains the net-R scorer (ml/netr.py) with its honest protocol (walk-forward on dev, last 20% of dev
days as the model's test period, research holdout excluded), then runs the portfolio backtest on
that test period under several selection rules:

- every setup (no budget), the current reality
- first k per day, no model
- model, ranked in time order (same-minute ties best-first), k per day (tradable live)
- model, hindsight top k per day (NOT tradable: uses the whole day's scores; the ranking ceiling)
- model, score threshold only (the earlier approach)
- model threshold + first k per day (tradable live: only setups the model rates above its threshold)

Every row uses the same fills and the same cost model as the research datasets.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from ..backtest import (
    BacktestConfig,
    _metrics_with_breakdown,
    _simulate_portfolio,
    find_setups,
    fixed_fractional_sizer,
    load_frames,
    simulate_fill,
)
from ..ml import netr
from .experiments import REGISTRY, dataset_path
from .report import bootstrap_ci


@dataclass
class TopKRow:
    rule: str
    k: str
    tradable: bool
    metrics: dict
    ci: tuple[float, float]
    skipped: dict


def score_test_period(ds: pd.DataFrame, target: str = "net_reg") -> tuple[netr.NetReport, dict]:
    v = netr.Variant(f"{target}-base", target=target, features=list(netr.BASE_FEATURES))
    rep = netr.run(ds, v)
    preds = rep.test_predictions
    lookup = {(r.symbol, pd.Timestamp(r.timestamp)): float(r.score) for r in preds.itertuples()}
    return rep, lookup


def run_topk(experiment: str, ks: list[int], target: str = "net_reg", progress=print) -> tuple[netr.NetReport, list[TopKRow]]:
    e = REGISTRY[experiment]
    ds = pd.read_parquet(dataset_path(experiment))
    progress(f"Training {target} on {experiment} (walk-forward, holdout excluded)...")
    rep, lookup = score_test_period(ds, target)
    start, end = date.fromisoformat(rep.test_days[0]), date.fromisoformat(rep.test_days[1])
    symbols = sorted(rep.test_predictions["symbol"].unique())

    progress(f"Loading bars for {len(symbols)} symbols, {start}..{end}...")
    frames, n_days = load_frames(symbols, start, end)
    setups = find_setups(frames, start, end, e.strategies())
    progress(f"Simulating fills for {len(setups)} setups...")
    fills = [(s, simulate_fill(s, frames[s.symbol], slippage_bps=e.cost.slippage_bps(s.features.get("atr_pct")))) for s in setups]
    matched = sum((s.symbol, s.timestamp) in lookup for s in setups)
    progress(f"{matched}/{len(setups)} setups have a model score")

    scorer = lambda s: lookup.get((s.symbol, s.timestamp), float("nan"))  # noqa: E731
    names = [s.name for s in e.strategies()]
    base = BacktestConfig().resolved()
    sizer = fixed_fractional_sizer(base.risk_per_trade_pct)

    def sim(rule, k, tradable, sc, min_score, **cfg_kw) -> TopKRow:
        from dataclasses import replace

        cfg = replace(base, **cfg_kw)
        trades, skipped = _simulate_portfolio(fills, cfg, sc, min_score, sizer)
        m = _metrics_with_breakdown(trades, cfg.initial_equity, n_days, names)
        if len(trades):
            ci = bootstrap_ci(trades["r_multiple"].to_numpy(float), trades["entry_time"].dt.date.to_numpy())
        else:
            ci = (float("nan"), float("nan"))
        return TopKRow(rule, k, tradable, m, ci, dict(skipped))

    rows = [sim("every setup (3 slots)", "-", True, None, 0.0)]
    rows.append(sim("model threshold (3 slots)", "-", True, scorer, rep.threshold))
    for k in ks:
        rows.append(sim("first k, no model", str(k), True, None, 0.0, max_trades_per_day=k, max_open_positions=k))
        rows.append(sim("model rank, time order", str(k), True, scorer, -np.inf, max_trades_per_day=k, max_open_positions=k))
        rows.append(sim("model threshold, first k", str(k), True, scorer, rep.threshold, max_trades_per_day=k, max_open_positions=k))
        rows.append(
            sim("model rank, hindsight", str(k), False, scorer, -np.inf, max_trades_per_day=k, max_open_positions=k, selection="hindsight")
        )
    return rep, rows


def print_topk(rep: netr.NetReport, rows: list[TopKRow], console=None) -> None:
    from rich.console import Console
    from rich.table import Table

    console = console or Console()
    t = Table(title=f"Portfolio backtest, model TEST period {rep.test_days[0]}..{rep.test_days[1]} (net of costs)", header_style="bold")
    for c in ("rule", "k/day", "live?", "trades", "/day", "win", "avg R [95% CI]", "return", "max DD", "PF"):
        t.add_column(c, justify="left" if c in ("rule",) else "right")
    for r in rows:
        m = r.metrics
        pf = m["profit_factor"]
        t.add_row(
            r.rule, r.k, "yes" if r.tradable else "[red]no[/]", str(m["trades"]), f"{m['trades_per_day']:.2f}",
            f"{m['win_rate']:.0%}", f"{m['avg_r']:+.3f} [{r.ci[0]:+.3f}, {r.ci[1]:+.3f}]",
            f"{m['total_return_pct']:+.1f}%", f"{m['max_drawdown_pct']:.1f}%",
            "n/a" if pf != pf else f"{pf:.2f}",
        )
    console.print(t)
    console.print("[dim]'hindsight' picks each day's k best scores knowing the whole day; it cannot be traded live and only shows the ceiling for ranking.[/]")
