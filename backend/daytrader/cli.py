from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import typer
from rich.console import Console
from rich.table import Table

from .config import get_settings
from .indicators import prepare
from .strategies import Setup, default_strategies

app = typer.Typer(help="dayTrader: human-in-the-loop trade recommender", no_args_is_help=True)

from .research.cli import app as research_app  # noqa: E402

app.add_typer(research_app, name="research")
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
def train(
    dataset: str = typer.Option(..., help="Dataset name from build-dataset"),
    test_frac: float = typer.Option(0.2, help="Fraction of most recent days held out as the test set"),
    save: bool = typer.Option(True, help="Save the production model to the registry"),
    backtest: bool = typer.Option(True, help="Also run a portfolio backtest of the test period"),
    target: str = typer.Option(
        "gross_cls",
        help="gross_cls (legacy: P(target) -> p*RR-(1-p)), net_cls, net_reg (Huber on net R) "
        "or net_cls_iso (P(net R>0) + isotonic -> expected net R). All exclude the research holdout.",
    ),
    regime: bool = typer.Option(True, help="net_* targets: include the regime features"),
    augment: bool = typer.Option(False, help="net_* targets: compute regime features for an older dataset first"),
) -> None:
    """Walk-forward train the setup scorer, report out-of-sample results, save the model."""
    from .ml.dataset import load_dataset
    from .ml.model import save_model
    from .ml.train import walk_forward

    ds = load_dataset(dataset)
    if target != "gross_cls":
        _train_net(ds, dataset, target, test_frac, save, regime, augment)
        return
    with console.status(f"Training on {len(ds)} setups..."):
        report, final = walk_forward(ds, test_frac=test_frac)
    console.print(f"DEV {report.dev_days[0]} .. {report.dev_days[1]}   TEST {report.test_days[0]} .. {report.test_days[1]}")
    console.print(f"Walk-forward AUC (dev): [bold]{report.oos_auc:.3f}[/]   Test AUC: [bold]{report.test_auc:.3f}[/]")
    console.print(f"Chosen expected-R threshold: [bold]{report.threshold}[/] (picked on dev only)")
    t = Table(title="Held-out TEST period", header_style="bold")
    for c in ("group", "setups", "hit rate", "avg R", "total R"):
        t.add_column(c)

    def row(name, s):
        t.add_row(name, str(s["n"]), f"{s['hit_rate']:.1%}", f"{s['avg_r']:+.3f}", f"{s['total_r']:+.1f}")

    row("all setups", report.test_all)
    row("model-selected", report.test_selected)
    for strat, v in report.by_strategy.items():
        row(f"{strat}: all", v["all"])
        row(f"{strat}: selected", v["selected"])
    console.print(t)

    _print_calibration(report.test_calibration, "target first")

    if backtest:
        # Portfolio-level check on the TEST period using the dev-trained model's predictions
        # (out-of-sample), with position limits, next-bar fills and slippage.
        from .backtest import print_report, run_backtest

        preds = report.test_predictions
        lookup = {(r.symbol, pd.Timestamp(r.timestamp)): r.exp_r for r in preds.itertuples()}
        scorer = lambda s: lookup.get((s.symbol, s.timestamp), float("-inf"))  # noqa: E731
        with console.status("Backtesting the test period with and without the model..."):
            res = run_backtest(
                sorted(ds["symbol"].unique()),
                date.fromisoformat(report.test_days[0]),
                date.fromisoformat(report.test_days[1]),
                scorer=scorer,
                min_score=report.threshold,
            )
        print_report(res, console)

    if save:
        path = save_model(final, report.to_dict(), dataset)
        console.print(f"Saved model to {path}")


def _print_calibration(c: dict | None, event: str) -> None:
    if c is None:
        return
    console.print(f"Calibration on TEST, P({event}): predicted {c['mean_predicted']:.1%}, happened {c['observed']:.1%}; "
                  f"average gap {c['calibration_error']:.1%}; Brier skill vs base rate {c['skill']:+.3f} (0 = none)")


def _train_net(ds: pd.DataFrame, dataset: str, target: str, test_frac: float, save: bool, regime: bool, augment: bool) -> None:
    from .ml import netr
    from .ml.model import save_model
    from .ml.regime import augment as add_regime
    from .research.report import fmt_block

    if augment:
        with console.status("Computing regime features from cached bars..."):
            ds = add_regime(netr.dev_only(ds))
    v = netr.Variant(f"{target}{'' if regime else '-base'}", target=target,
                     features=list(netr.FEATURES if regime else netr.BASE_FEATURES))
    with console.status(f"Walk-forward training {v.name} on {len(ds)} setups (holdout excluded)..."):
        rep = netr.run(ds, v, test_frac=test_frac)
    console.print(f"DEV {rep.dev_days[0]} .. {rep.dev_days[1]}   TEST {rep.test_days[0]} .. {rep.test_days[1]}  (research holdout excluded)")
    console.print(f"Walk-forward AUC (net R>0): [bold]{rep.oos_auc:.3f}[/]   Test AUC: [bold]{rep.test['auc']:.3f}[/]")
    console.print(f"Threshold {rep.threshold:+.3f} (keep top {rep.keep_frac:.0%} of OOS scores; picked on walk-forward OOS only)")
    t = Table(title="Held-out TEST period, net of costs", header_style="bold")
    for c in ("group", "net R [95% CI]", "hit", "trades/day"):
        t.add_column(c)
    t.add_row("all setups", fmt_block(rep.test["all"]), f"{rep.test['all']['hit']:.1%}", f"{rep.test['trades_per_day_all']:.1f}")
    t.add_row("model-selected", fmt_block(rep.test["selected"]), f"{rep.test['selected']['hit']:.1%}", f"{rep.test['trades_per_day_sel']:.1f}")
    d = rep.test["sel_minus_all"]
    t.add_row("selected - all", f"{d['avg']:+.3f}R [{d['ci_lo']:+.3f}, {d['ci_hi']:+.3f}]", "", "")
    for s, b in rep.by_strategy.items():
        t.add_row(f"{s}: all", fmt_block(b["all"]), f"{b['all']['hit']:.1%}", "")
        t.add_row(f"{s}: selected", fmt_block(b["selected"]), f"{b['selected']['hit']:.1%}", "")
    console.print(t)
    _print_calibration(rep.test_calibration, "target first" if target == "gross_cls" else "net R > 0")
    if save:
        final = netr.fit_final(ds, v)
        path = save_model(final, rep.to_dict(), dataset, features=v.features, score_type=target, calibration=rep.iso)
        console.print(f"Saved model to {path}")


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


def _engine_config(enable: str, model: str, budget: int | None):
    from dataclasses import replace as _replace

    from .engine import EngineConfig

    cfg = EngineConfig.from_settings()
    if enable:
        cfg = _replace(cfg, enabled_for_live=frozenset(x.strip() for x in enable.split(",") if x.strip()))
    if model:
        cfg = _replace(cfg, model=None if model.lower() == "none" else model)
    if budget is not None:
        cfg = _replace(cfg, daily_budget=budget)
    return cfg


def _print_decisions(decisions) -> None:
    for d in decisions:
        console.print(d.line(), markup=False, highlight=False, soft_wrap=True)
    n = sum(d.status == "PROPOSED" for d in decisions)
    console.print(f"[bold]{n}[/] proposed, {len(decisions) - n} shadow.")


REPLAY_DB = f"sqlite:///{(Path(__file__).resolve().parents[1] / 'replay.db').as_posix()}"


@app.command()
def replay(
    day: str = typer.Option(..., "--date", help="Past session to replay, YYYY-MM-DD"),
    speed: float = typer.Option(0.0, help="0 = as fast as possible; N = N x real time (60 = one bar per second)"),
    symbols: str = typer.Option("", help="Comma-separated; defaults to WATCHLIST"),
    start: str = typer.Option("", help="Replay from HH:MM ET (earlier bars are warm-up)"),
    db: str = typer.Option(REPLAY_DB, help="Proposal store for the replay (never the live database)"),
    keep: bool = typer.Option(False, help="Keep existing rows in the replay database instead of starting fresh"),
    enable: str = typer.Option("", help="TESTING ONLY: strategies to treat as enabled_for_live in this replay"),
    model: str = typer.Option("", help="Model version for the model gate ('none' disables it); default ENGINE_MODEL"),
    equity: float = typer.Option(100_000.0, help="Stub paper account equity"),
    budget: int | None = typer.Option(None, help="Override the daily proposal budget k"),
    explain: bool = typer.Option(False, help="Afterwards, explain each proposal with Ollama (template if it is down)"),
) -> None:
    """Run the live engine on a past session (SIP bars, fake clock, stub $100k account).
    Never touches the broker. Point the API at --db to watch proposals arrive."""
    import logging
    from datetime import time as _time

    from . import proposals as P
    from .engine import StubAccount, run_replay
    from .proposals.models import Base

    if db == get_settings().database_url:
        raise typer.BadParameter("refusing to replay into the live proposal database; use a separate --db")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    engine_db = P.init_db(db)
    if not keep:
        Base.metadata.drop_all(engine_db)
        Base.metadata.create_all(engine_db)
    d = date.fromisoformat(day)
    syms = [x.strip().upper() for x in symbols.split(",") if x.strip()] or get_settings().symbols
    cfg = _engine_config(enable, model, budget)
    console.print(f"Replaying {d} for {', '.join(syms)} at {'max speed' if not speed else f'{speed:g}x'}; "
                  f"enabled_for_live={sorted(cfg.enabled_for_live) or 'none (shadow mode)'}; model={cfg.model}; "
                  f"db={db}")
    eng = run_replay(
        d, syms, cfg, speed=speed, account=StubAccount(equity=equity, buying_power=2 * equity),
        start=_time.fromisoformat(start) if start else None,
    )
    _print_decisions(eng.decisions)
    if explain:
        from .explain import OllamaClient, explain_and_store

        client = OllamaClient.from_settings()
        ids = [d.proposal_id for d in sorted(eng.decisions, key=lambda d: d.status != "PROPOSED")]
        for pid in ids:
            e = explain_and_store(pid, client, force=True, publish=False)
            if e is not None:
                console.print(f"\n[bold]#{pid}[/] ({e.source}, {e.latency_ms or 0} ms)\n{e.text}")


@app.command()
def engine(symbols: str = typer.Option("", help="Comma-separated; defaults to WATCHLIST")) -> None:
    """Run the proposal engine on the live IEX stream (paper account, read-only). Strategies
    not listed in ENGINE_ENABLED_STRATEGIES run in shadow mode."""
    import logging

    from . import proposals as P
    from .engine.live import build_live

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    P.init_db()
    syms = [x.strip().upper() for x in symbols.split(",") if x.strip()] or get_settings().symbols
    feed, eng = build_live(syms)
    c = eng.config
    console.print(f"Engine on {', '.join(syms)}; enabled_for_live={sorted(c.enabled_for_live) or 'none (shadow mode)'}; "
                  f"model={c.model} ({'loaded' if eng.scorer else eng.model_error or 'disabled'}); budget k={c.daily_budget}")
    try:
        feed.run()
    except KeyboardInterrupt:
        feed.stop()
        _print_decisions(eng.decisions)


@app.command("explain")
def explain_cmd(
    proposal_id: int = typer.Argument(..., help="Proposal id"),
    db: str = typer.Option("", help="Database URL (default DATABASE_URL); e.g. sqlite:///replay.db"),
    template: bool = typer.Option(False, "--template", help="Skip Ollama; write the deterministic template"),
    save: bool = typer.Option(True, help="Store the rationale (--no-save just prints it)"),
) -> None:
    """(Re)explain one proposal: Ollama restates its trail, numbers are checked against the
    trail, and the template is used if Ollama is down or the answer is rejected."""
    import logging

    from . import proposals as P
    from .explain import OllamaClient, explain, explain_and_store

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    P.init_db(db or None)
    client = None if template else OllamaClient.from_settings()
    if save:
        e = explain_and_store(proposal_id, client, force=True)
    else:
        e = explain(P.get(proposal_id).to_dict(), client)
    assert e is not None
    console.print(f"[bold]Proposal {proposal_id}[/]: source={e.source} attempts={e.attempts} "
                  f"latency={e.latency_ms} ms" + (f" fallback: {e.fallback_reason}" if e.fallback_reason else ""))
    console.print(e.text, markup=False, highlight=False)


notify_app = typer.Typer(help="Email alerts: test the setup, send a summary", no_args_is_help=True)
app.add_typer(notify_app, name="notify")


def _notifier(db: str):
    from . import proposals as P
    from .notify import Notifier

    P.init_db(db or None)
    return Notifier.from_settings()


@notify_app.command("test")
def notify_test(db: str = typer.Option("", help="Database URL for the notification log (default DATABASE_URL)")) -> None:
    """Send a test email (or write it to backend/outbox/ when SMTP is not configured)."""
    n = _notifier(db)
    console.print(f"Transport: {n.mailer.transport}")
    where = n.send_test()
    if where == "failed":
        console.print("[red]SMTP send failed[/]: check SMTP_USER / SMTP_APP_PASSWORD (a copy is in the outbox).")
        raise typer.Exit(1)
    console.print(f"Test email: {where}" + ("" if n.mailer.enabled else " (no SMTP credentials: written to the outbox)"))


@notify_app.command("eod")
def notify_eod(
    day: str = typer.Option("", "--date", help="YYYY-MM-DD (default: today, ET)"),
    db: str = typer.Option("", help="Database URL (default DATABASE_URL)"),
) -> None:
    """Send the end-of-day summary now (even if one was already sent for that day)."""
    from datetime import datetime as _dt

    from .explain.facts import NY

    n = _notifier(db)
    d = date.fromisoformat(day) if day else _dt.now(NY).date()
    console.print(f"EOD {d}: {n.send_eod(d, force=True)}")


@notify_app.command("proposal")
def notify_proposal(
    proposal_id: int = typer.Argument(..., help="Proposal id"),
    db: str = typer.Option("", help="Database URL (default DATABASE_URL)"),
) -> None:
    """Send the new-proposal email for one proposal (preview; ignores de-duplication)."""
    from . import proposals as P
    from .notify.emails import proposal_email

    n = _notifier(db)
    console.print(n.deliver(proposal_email(P.get(proposal_id).to_dict(), n.dashboard_url), force=True))


@app.command()
def alerts(db: str = typer.Option("", help="Database URL (default DATABASE_URL)")) -> None:
    """Run explanations + email alerts without the API. `serve` already runs them: use this
    only when the API is not running, never both on the same database."""
    import logging
    import time as _t

    from . import proposals as P
    from .followup import Followup

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    P.init_db(db or None)
    fu = Followup.from_settings().start()
    console.print("Following proposals (Ctrl+C to stop)")
    try:
        while True:
            _t.sleep(1)
    except KeyboardInterrupt:
        fu.stop()


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", help="Bind address (localhost only by default)"),
    port: int = typer.Option(8000, help="Port"),
    reload: bool = typer.Option(False, help="Auto-reload on code changes (development)"),
) -> None:
    """Run the dashboard API (REST + websocket) with approval re-checks and paper order execution."""
    import uvicorn

    from .api.auth import bind_error

    settings = get_settings()
    err = bind_error(host, settings.dashboard_password)
    if err:
        console.print(f"[red]{err}[/]")
        raise typer.Exit(2)
    if not settings.dashboard_password:
        console.print("[yellow]No DASHBOARD_PASSWORD set: no auth, local access only (see docs/SETUP.md).[/]")
    import logging

    # daytrader.* INFO logs (explanations, emails, orders) next to uvicorn's own
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    uvicorn.run("daytrader.execution.server:create_server_app", factory=True, host=host, port=port, reload=reload)


@app.command("news-collect")
def news_collect(
    db: str = typer.Option("", help="File to save to (default backend/news_live.db)"),
    every: float = typer.Option(60.0, min=30.0, help="Seconds between checks"),
    checks: int = typer.Option(0, help="Stop after this many checks (0 = run until Ctrl+C)"),
    status: bool = typer.Option(False, "--status", help="Show what has been collected and exit"),
) -> None:
    """Save live headlines with the time we first saw them. Never touches proposals or orders."""
    import logging

    from .data.news_live import NewsStore, OneTry, collect

    store = NewsStore(db or None)
    if status:
        s = store.status()
        console.print(f"{s['articles']} articles, {s['versions']} versions ({s['backfilled']} found late). Last good check: {s['last_ok'] or 'never'}")
        for started, last, n, why in s["runs"]:
            console.print(f"  listened {started} to {last}, {n} checks, {why or 'still running or cut off'}")
        return
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    console.print(f"Collecting headlines into {store.path} (Ctrl+C to stop)")
    collect(store, OneTry(), every=every, checks=checks or None)


if __name__ == "__main__":
    app()
