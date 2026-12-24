from __future__ import annotations

import time
from datetime import date

import typer
from rich.console import Console

app = typer.Typer(help="Edge research: universe, data backfill, experiments", no_args_is_help=True)
console = Console()


@app.command()
def universe(
    start: str = typer.Option("2024-01-02", help="Start of the stats window"),
    end: str = typer.Option("2026-12-18", help="End of the stats window"),
) -> None:
    """Filter the candidate list to liquid names and save research_universe.json."""
    from .universe import CANDIDATES, build_universe

    syms = build_universe(date.fromisoformat(start), date.fromisoformat(end))
    console.print(f"{len(syms)} of {len(CANDIDATES)} candidates pass the liquidity filter:")
    console.print(", ".join(syms))
    dropped = sorted(set(CANDIDATES) - set(syms))
    if dropped:
        console.print(f"[dim]Dropped: {', '.join(dropped)}[/]")


@app.command()
def backfill(
    start: str = typer.Option("2023-11-15", help="First day (includes warm-up before 2024)"),
    end: str = typer.Option("2026-12-18", help="Last day"),
    symbols: str = typer.Option("", help="Comma-separated; defaults to the research universe"),
) -> None:
    """Download and cache 1-minute split-adjusted SIP bars for the research universe."""
    from ..data.calendar import sessions
    from ..data.historical import get_bars
    from .universe import load_universe

    s, e = date.fromisoformat(start), date.fromisoformat(end)
    syms = [x.strip().upper() for x in symbols.split(",") if x.strip()] or load_universe()
    sessions(s, e)  # warm the calendar cache once
    t0 = time.time()
    failed = []
    for k, sym in enumerate(syms, 1):
        try:
            bars = get_bars(sym, s, e)
            print(f"[{k}/{len(syms)}] {sym}: {len(bars):,} bars ({time.time() - t0:.0f}s elapsed)", flush=True)
        except Exception as exc:  # keep going; report at the end
            failed.append(sym)
            print(f"[{k}/{len(syms)}] {sym}: FAILED {exc!r}", flush=True)
    print(f"Done in {time.time() - t0:.0f}s. Failed: {failed or 'none'}", flush=True)


@app.command("list")
def list_experiments() -> None:
    """List registered experiments."""
    from .experiments import REGISTRY, dataset_path

    for e in REGISTRY.values():
        cached = "cached" if dataset_path(e.name).exists() else "not built"
        console.print(f"[bold]{e.name}[/] ({cached}): {e.description}")


@app.command()
def run(
    name: str = typer.Argument(..., help="Experiment name (see `research list`)"),
    workers: int = typer.Option(6, help="Parallel processes for building the dataset"),
    rebuild: bool = typer.Option(False, help="Rebuild the dataset even if cached"),
    final: bool = typer.Option(False, "--final", help="Include the LOCKED holdout (2026-10-01+). Use once, at the end."),
) -> None:
    """Build (or load) an experiment's dataset and print the standard net-of-cost report."""
    from .experiments import run as run_experiment
    from .report import HOLDOUT_START, print_summary

    if final:
        console.print(f"[bold red]Including the locked holdout ({HOLDOUT_START} onward).[/] This is logged.")
    t0 = time.time()
    with console.status(f"Running {name}...") as status:
        e, ds, s = run_experiment(
            name, workers=workers, rebuild=rebuild, include_holdout=final,
            progress=lambda sym: status.update(f"Running {name}: {sym}"),
        )
    print_summary(s, console, title=f"{e.name}: {e.description}")
    console.print(f"[dim]{len(ds)} setups total, {time.time() - t0:.0f}s. Logged to docs/experiments.csv[/]")


@app.command()
def r6b(
    out: str = typer.Option("", help="Also write the markdown report to this file"),
) -> None:
    """R6b (issue #52): run the pre-registered RSI(2) drift tests and print the markdown report."""
    from pathlib import Path

    from .r6b import run_all

    t0 = time.time()
    md = run_all(progress=lambda m: print(f"[{time.time() - t0:.0f}s] {m}", flush=True))
    print(md)
    if out:
        Path(out).write_text(md, encoding="utf-8")


@app.command()
def topk(
    name: str = typer.Argument("baseline", help="Experiment whose dataset to use"),
    ks: str = typer.Option("1,3,5", help="Comma-separated daily trade budgets"),
    target: str = typer.Option("net_reg", help="Scorer target (see `daytrader train --help`)"),
) -> None:
    """Compare taking every setup vs. the top k per day (first-come, model-ranked, hindsight)."""
    from .topk import print_topk, run_topk

    rep, rows = run_topk(name, [int(x) for x in ks.split(",") if x.strip()], target=target,
                         progress=lambda m: console.print(f"[dim]{m}[/]"))
    print_topk(rep, rows, console)


@app.command()
def news(
    symbols: str = typer.Option("", help="Comma-separated; defaults to the research universe (+ R8's S&P 500 list if given)"),
    start_year: int = typer.Option(2016, help="First calendar year"),
) -> None:
    """R9: download Alpaca news headlines (metadata only) per symbol and year; resumable."""
    from ..data.news import coverage, download
    from .universe import load_universe

    syms = [x.strip().upper() for x in symbols.split(",") if x.strip()] or load_universe()
    download(syms, start_year=start_year, progress=lambda m: print(m, flush=True))
    print(coverage(syms).to_string(), flush=True)


@app.command()
def edgar(
    symbols: str = typer.Option("", help="Comma-separated; defaults to the research universe"),
) -> None:
    """R9: download SEC EDGAR 8-K filing times and items per symbol (the historical catalyst source)."""
    from ..data.edgar import download_8k
    from .universe import load_universe

    syms = [x.strip().upper() for x in symbols.split(",") if x.strip()] or load_universe()
    download_8k(syms, progress=lambda m: print(m, flush=True))


@app.command()
def r9(
    stage: str = typer.Argument("all", help="discovery | check | confirm | all"),
    out: str = typer.Option("", help="Also write the markdown report to this file"),
    workers: int = typer.Option(2, help="Processes for the minute-bar ORB dataset (dev)"),
    no_log: bool = typer.Option(False, "--no-log", help="Only re-summarize cached datasets; append nothing to docs/experiments.csv"),
) -> None:
    """R9 (issue #73): run the pre-registered stocks-in-play tests and print the markdown report."""
    from pathlib import Path

    from .r9 import run_stage

    t0 = time.time()
    md = run_stage(stage, workers=workers, progress=lambda m: print(f"[{time.time() - t0:.0f}s] {m}", flush=True), log=not no_log)
    print(md)
    if out:
        Path(out).write_text(md, encoding="utf-8")
