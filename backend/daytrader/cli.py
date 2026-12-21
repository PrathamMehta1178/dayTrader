from __future__ import annotations

from datetime import date

import pandas as pd
import typer
from rich.console import Console
from rich.table import Table

from .config import get_settings
from .indicators import prepare
from .strategies import Setup, default_strategies

app = typer.Typer(help="dayTrader: human-in-the-loop trade recommender", no_args_is_help=True)
console = Console()


def scan_day(symbol: str, day: date) -> list[Setup]:
    from .data.calendar import session_closes
    from .data.historical import get_bars_with_history

    bars = get_bars_with_history(symbol, day)
    if bars.empty:
        return []
    df = prepare(bars, closes=session_closes(bars.index[0].date(), day))
    start = pd.Timestamp(day, tz="America/New_York")
    out: list[Setup] = []
    for strat in default_strategies():
        out.extend(strat.scan(df, symbol, start=start))
    return [s for s in out if s.timestamp.date() == day]


def print_setup(s: Setup) -> None:
    color = "green" if s.side == "long" else "red"
    console.rule(
        f"[bold]{s.symbol}[/] [{color}]{s.side.upper()}[/] via {s.strategy} @ {s.timestamp:%H:%M} ET"
    )
    console.print(
        f"entry [bold]{s.entry:.2f}[/]  stop {s.stop:.2f}  target {s.target:.2f}  "
        f"risk/share {s.risk_per_share:.2f}  R:R {s.reward_risk:.2f}"
    )
    t = Table(show_header=True, header_style="bold")
    for col in ("check", "ok", "value", "threshold", "detail"):
        t.add_column(col)
    for c in s.checks:
        t.add_row(c.name, "[green]PASS[/]" if c.passed else "[red]FAIL[/]", str(c.value), c.threshold, c.detail)
    console.print(t)


@app.command()
def scan(
    day: str = typer.Option(..., "--date", help="Session date YYYY-MM-DD (must be in the past)"),
    symbols: str = typer.Option("", help="Comma-separated; defaults to WATCHLIST"),
) -> None:
    """Replay one past session and print every setup the strategies would have found."""
    d = date.fromisoformat(day)
    syms = [x.strip().upper() for x in symbols.split(",") if x.strip()] or get_settings().symbols
    total = 0
    for sym in syms:
        with console.status(f"Scanning {sym}..."):
            setups = scan_day(sym, d)
        for s in setups:
            print_setup(s)
        total += len(setups)
    console.print(f"\n[bold]{total}[/] setups across {len(syms)} symbols on {d}.")


@app.command("build-dataset")
def build_dataset_cmd(
    start: str = typer.Option(..., help="First session YYYY-MM-DD"),
    end: str = typer.Option(..., help="Last session YYYY-MM-DD"),
    name: str = typer.Option("", help="Dataset name (default: <start>_<end>)"),
    symbols: str = typer.Option("", help="Comma-separated; defaults to WATCHLIST"),
) -> None:
    """Run strategies over history, label every setup, and save the ML training set."""
    from .ml.dataset import build_dataset, save_dataset

    s, e = date.fromisoformat(start), date.fromisoformat(end)
    syms = [x.strip().upper() for x in symbols.split(",") if x.strip()] or get_settings().symbols
    with console.status("Building dataset...") as status:
        ds = build_dataset(s, e, syms, progress=lambda sym: status.update(f"Building dataset: {sym}"))
    name = name or f"{s}_{e}"
    path = save_dataset(ds, name, {"start": s, "end": e, "symbols": syms, "rows": len(ds)})
    console.print(f"Saved [bold]{len(ds)}[/] labeled setups to {path}")
    if not ds.empty:
        t = ds.groupby("strategy").agg(n=("r_multiple", "size"), hit_rate=("hit_target", "mean"), avg_R=("r_multiple", "mean"))
        console.print(t.round(3).to_string())


@app.command()
def stream(symbols: str = typer.Option("", help="Comma-separated; defaults to WATCHLIST")) -> None:
    """Stream live 1-minute IEX bars (market hours) and print each with its indicators."""
    import logging

    from .data.live import LiveBarFeed

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    syms = [x.strip().upper() for x in symbols.split(",") if x.strip()] or get_settings().symbols

    def show(sym: str, frame: pd.DataFrame) -> None:
        r = prepare(frame.tail(390 * 12)).iloc[-1]
        console.print(
            f"{frame.index[-1]:%H:%M} [bold]{sym:<5}[/] close {r['close']:.2f}  vwap {r['vwap']:.2f}  "
            f"rsi {r['rsi']:.0f}  relvol {r['rel_volume']:.2f}"
        )

    feed = LiveBarFeed(syms)
    feed.add_listener(show)
    console.print(f"Streaming {len(syms)} symbols (IEX). Ctrl+C to stop.")
    feed.run()


@app.command()
def backtest(
    start: str = typer.Option(..., help="First session YYYY-MM-DD"),
    end: str = typer.Option(..., help="Last session YYYY-MM-DD"),
    symbols: str = typer.Option("", help="Comma-separated; defaults to WATCHLIST"),
    slippage_bps: float = typer.Option(2.0, "--slippage-bps", help="Slippage per side, basis points"),
    equity: float = typer.Option(100_000.0, help="Starting (paper) equity"),
    out: str = typer.Option("", help="Save trades to this CSV path"),
) -> None:
    """Replay history through the strategies with next-bar fills, slippage and portfolio rules."""
    from .backtest import BacktestConfig, print_report, run_backtest

    syms = [x.strip().upper() for x in symbols.split(",") if x.strip()] or get_settings().symbols
    with console.status(f"Backtesting {len(syms)} symbols {start} -> {end}..."):
        res = run_backtest(
            syms, date.fromisoformat(start), date.fromisoformat(end),
            config=BacktestConfig(initial_equity=equity, slippage_bps=slippage_bps),
        )
    print_report(res, console)
    if out:
        res.trades.to_csv(out, index=False)
        console.print(f"Saved {len(res.trades)} trades to {out}")


if __name__ == "__main__":
    app()
