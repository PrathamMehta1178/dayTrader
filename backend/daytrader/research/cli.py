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


@app.command("sp500-download")
def sp500_download(
    kind: str = typer.Argument("archive", help="archive (2016-2023 symbol-year files) or dev (2024-01..2026-09 day files)"),
    per_minute: float = typer.Option(150, help="HTTP requests per minute (Alpaca free plan: 200)"),
    threads: int = typer.Option(3, help="Concurrent requests"),
    years: str = typer.Option("", help="Archive years, comma-separated (default 2016-2023)"),
) -> None:
    """R8 (#72): resumable bulk minute-bar download for the point-in-time S&P 500."""
    from .r8_data import download

    ys = [int(y) for y in years.split(",") if y.strip()] or None
    download(kind, per_minute=per_minute, threads=threads, years=ys, log=lambda m: print(m, flush=True))


@app.command("sp500-coverage")
def sp500_coverage() -> None:
    """R8 (#72): members per year with Alpaca minute bars (survivorship left in the data)."""
    from .r8_data import coverage

    df = coverage()
    print(df.drop(columns="missing_names").to_string(index=False))
    for _, r in df.iterrows():
        if r["missing_names"]:
            print(f"{r['year']} missing: {r['missing_names']}")


@app.command("r8-build")
def r8_build(
    spec: str = typer.Option("archive", help="archive (2016-01-04..2023-12-29) or confirm (2024-01-02..2026-09-30)"),
    workers: int = typer.Option(2, help="Processes (keep at 2 on the shared machine)"),
    symbols: str = typer.Option("", help="Comma-separated subset (default: every member in the period)"),
) -> None:
    """R8 (#72): build per-symbol setup + grid rows for the point-in-time S&P 500 (resumable)."""
    from . import exp_r8
    from .r8 import build
    from .universe_sp500 import tickers_between

    sp = exp_r8.ARCHIVE_SPEC if spec == "archive" else exp_r8.CONFIRM_SPEC
    syms = [x.strip() for x in symbols.split(",") if x.strip()] or tickers_between(sp.start, sp.end)
    build(sp, syms, workers=workers, log=lambda m: print(m, flush=True))


@app.command("r8-report")
def r8_report(out: str = typer.Option("", help="Also write the markdown report to this file")) -> None:
    """R8 (#72): run H1-H4 on the built archive dataset (logs every config) and print the report."""
    from pathlib import Path

    from .exp_r8 import run_all

    t0 = time.time()
    md = run_all(progress=lambda m: print(f"[{time.time() - t0:.0f}s] {m}", flush=True))
    print(md)
    if out:
        Path(out).write_text(md, encoding="utf-8")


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


@app.command("r10-snapshot")
def r10_snapshot(
    workers: int = typer.Option(2, help="Processes (at most 2 on the shared machine)"),
    symbols: str = typer.Option("", help="Comma-separated subset (default: every member 2016-01-04..2026-09-30)"),
) -> None:
    """R10 (#75): one compact row per (symbol, session) from the minute archive + dev cache (resumable)."""
    from .panel import FIRST_DAY, LAST_DAY, build_snapshot
    from .universe_sp500 import tickers_between

    syms = [x.strip() for x in symbols.split(",") if x.strip()] or tickers_between(FIRST_DAY, LAST_DAY)
    snap = build_snapshot(syms, workers=min(workers, 2), log=lambda m: print(m, flush=True))
    print(f"snapshot: {len(snap):,} rows, {snap['symbol'].nunique()} symbols, "
          f"{snap['day'].min().date()}..{snap['day'].max().date()}", flush=True)


@app.command()
def r10(
    out: str = typer.Option("", help="Also write the markdown report to this file"),
    no_log: bool = typer.Option(False, "--no-log", help="Append nothing to docs/experiments.csv"),
) -> None:
    """R10 (#75): pre-registered steps A (ICs), B (combining) and C (baskets) on the snapshot."""
    from pathlib import Path

    from .r10 import run_all

    t0 = time.time()
    md = run_all(progress=lambda m: print(f"[{time.time() - t0:.0f}s] {m}", flush=True), log=not no_log)
    print(md)
    if out:
        Path(out).write_text(md, encoding="utf-8")


@app.command()
def r11(
    stage: str = typer.Option("all", help="a, b, d, check, confirm, pairs or all (all stops at the gates)"),
    out: str = typer.Option("", help="Also write the markdown report to this file"),
    no_log: bool = typer.Option(False, "--no-log", help="Append nothing to docs/experiments.csv"),
) -> None:
    """R11: pre-registered linked-stock signals, hedged baskets and the pairs test, stage by stage."""
    from pathlib import Path

    from .r11 import STAGES, run_stage

    if stage not in STAGES:
        raise typer.BadParameter(f"one of {', '.join(STAGES)}", param_hint="--stage")
    t0 = time.time()
    md = run_stage(stage, progress=lambda m: print(f"[{time.time() - t0:.0f}s] {m}", flush=True), log=not no_log)
    print(md)
    if out:
        Path(out).write_text(md, encoding="utf-8")


@app.command()
def r12(
    part: str = typer.Option("all", help="index, robustness, stocks or all"),
    out: str = typer.Option("", help="Also write the markdown tables to this file"),
    no_log: bool = typer.Option(False, "--no-log", help="Append nothing to docs/experiments.csv"),
) -> None:
    """R12: exploratory search: index intraday momentum, filter pairs, and a strength score for sizing."""
    from pathlib import Path

    from .r12 import run

    if part not in ("all", "index", "robustness", "stocks"):
        raise typer.BadParameter("index, robustness, stocks or all", param_hint="--part")
    t0 = time.time()
    md = run(part, progress=lambda m: print(f"[{time.time() - t0:.0f}s] {m}", flush=True), log=not no_log)
    print(md)
    if out:
        Path(out).write_text(md, encoding="utf-8")


@app.command("r12-gates")
def r12_gates(
    out: str = typer.Option("", help="Also write the markdown tables to this file"),
    no_log: bool = typer.Option(False, "--no-log", help="Append nothing to docs/experiments.csv"),
) -> None:
    """R12: hypothetical run of the QQQ strategy through the model, risk and budget gates, approving what passes."""
    from pathlib import Path

    from . import r12, r12_gates as g

    t0 = time.time()
    log, md, _ = g.run(progress=lambda m: print(f"[{time.time() - t0:.0f}s] {m}", flush=True))
    if not no_log:
        print(f"{r12.write_log(g.rows_for_log(log))} rows added to {r12.LOG_FILE.name}")
    print(md)
    if out:
        Path(out).write_text(md, encoding="utf-8")


@app.command()
def r13(
    out: str = typer.Option("", help="Also write the markdown tables to this file"),
    no_log: bool = typer.Option(False, "--no-log", help="Append nothing to docs/experiments.csv"),
) -> None:
    """R13: hold a losing trade until it recovers, against selling it and against owning the market."""
    from pathlib import Path

    from .r13 import run_all

    t0 = time.time()
    md, _ = run_all(progress=lambda m: print(f"[{time.time() - t0:.0f}s] {m}", flush=True), log=not no_log)
    print(md)
    if out:
        Path(out).write_text(md, encoding="utf-8")


@app.command()
def r14(
    out: str = typer.Option("", help="Also write the markdown tables to this file"),
    no_log: bool = typer.Option(False, "--no-log", help="Append nothing to docs/experiments.csv"),
) -> None:
    """R14: can inputs known at 10:00 flag the days R12's QQQ momentum pays? Filter and sizing against every signal."""
    from pathlib import Path

    from .r14 import run_all

    t0 = time.time()
    md, _ = run_all(progress=lambda m: print(f"[{time.time() - t0:.0f}s] {m}", flush=True), log=not no_log)
    print(md)
    if out:
        Path(out).write_text(md, encoding="utf-8")


@app.command()
def r15(
    fetch: bool = typer.Option(False, "--fetch", help="Download the missing quotes first (hours; resumes where it stopped)"),
    out: str = typer.Option("", help="Also write the markdown tables to this file"),
    no_log: bool = typer.Option(False, "--no-log", help="Append nothing to docs/experiments.csv"),
) -> None:
    """R15: what our trades really cost, from historical bid and ask prices, against the assumed cost model."""
    from pathlib import Path

    from . import r15 as r

    say = r.timed(time.time())
    if fetch:
        r.download(say)
        return
    md, _ = r.run_all(say, log=not no_log)
    print(md)
    if out:
        Path(out).write_text(md, encoding="utf-8")
