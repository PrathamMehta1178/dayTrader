"""Experiment registry and runner.

An experiment = strategies (with params) + cost model + date range + universe. Register new ones
with `register(Experiment(...))` below, then `daytrader research run <name>`. Datasets are cached
per experiment; every run appends one line to docs/experiments.csv so we always know how many
things were tried (which matters when judging whether a result is luck).
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import date, datetime
from typing import Any

import pandas as pd

from ..config import ROOT
from ..costs import DEFAULT_COST, CostModel
from ..ml.dataset import DATASET_DIR, build_dataset
from ..provenance import file_sha256, git_revision
from ..strategies import Strategy, default_strategies
from .report import summarize

log = logging.getLogger("daytrader.research")

LOG_FILE = ROOT / "docs" / "experiments.csv"
MEGACAPS_25 = (
    "AAPL,MSFT,NVDA,AMD,TSLA,META,AMZN,GOOGL,NFLX,AVGO,SPY,QQQ,PLTR,COIN,UBER,JPM,BAC,XOM,INTC,MU,"
    "SMCI,SHOP,CRM,ORCL,DIS"
).split(",")


@dataclass
class Experiment:
    name: str
    description: str
    strategies: Callable[[], list[Strategy]] = default_strategies
    cost: CostModel = DEFAULT_COST
    start: date = date(2024, 1, 2)
    end: date = date(2026, 12, 18)
    symbols: list[str] | None = None  # None = research universe
    baseline_draws: int = 3
    tags: list[str] = field(default_factory=list)
    exit_policy: Any = None  # exits.ExitPolicy; None = fixed stop/target (label_setup)
    # Optional custom dataset builder (e, workers, progress) -> DataFrame with the report's columns
    # (timestamp, strategy, side, net_r, r_multiple, cost_r, ...). None = ml.dataset.build_dataset.
    builder: Callable | None = None


REGISTRY: dict[str, Experiment] = {}


def register(e: Experiment) -> Experiment:
    REGISTRY[e.name] = e
    return e


# ---------------------------------------------------------------------------------------------
# Registered experiments. Add new ones below; keep old ones so results stay reproducible.
# ---------------------------------------------------------------------------------------------
register(
    Experiment(
        "baseline",
        "Current ORB + VWAP reversion with default params, research universe, 2024-2026",
    )
)
register(
    Experiment(
        "baseline-megacap-y2026",
        "Reproduces the diagnosis: 25 mega-caps, 2025-12-15..2026-12-18",
        start=date(2025, 12, 15),
        symbols=MEGACAPS_25,
    )
)


def _git_sha() -> str:
    return git_revision()


def dataset_path(name: str):
    return DATASET_DIR / f"exp_{name}.parquet"


def _plain(o: Any) -> Any:
    """Objects as {type, attributes}, so equal settings give equal JSON."""
    if callable(o) and hasattr(o, "__qualname__"):
        return f"{o.__module__}.{o.__qualname__}"
    if hasattr(o, "__dict__"):
        return {"type": type(o).__qualname__, **vars(o)}
    return sorted(map(str, o)) if isinstance(o, (set, frozenset)) else str(o)


def fingerprint(e: Experiment, symbols: list[str]) -> str:
    """Hash of every setting that shapes the experiment's dataset."""
    d = {"start": e.start, "end": e.end, "symbols": sorted(symbols), "cost": e.cost, "baseline_draws": e.baseline_draws,
         "strategies": e.strategies(), "exit_policy": e.exit_policy, "builder": e.builder}
    return hashlib.sha256(json.dumps(d, default=_plain, sort_keys=True).encode()).hexdigest()


def meta_path(name: str):
    return dataset_path(name).with_suffix(".meta.json")


def _write_meta(e: Experiment, fp: str) -> None:
    meta = {"experiment": e.name, "built_at": datetime.now().isoformat(timespec="seconds"), "git": _git_sha(),
            "fingerprint": fp, "sha256": file_sha256(dataset_path(e.name))}
    meta_path(e.name).write_text(json.dumps(meta, indent=2))


def built_at_revision(name: str) -> str | None:
    p = meta_path(name)
    return json.loads(p.read_text()).get("git") if p.exists() else None


def _check_cached(e: Experiment, fp: str) -> None:
    """A cached dataset must match the settings it is about to be reported under."""
    p = meta_path(e.name)
    if not p.exists():
        log.warning("dataset for %s has no build record (built before these existed); --rebuild creates one", e.name)
        return
    meta = json.loads(p.read_text())
    if meta["fingerprint"] != fp:
        raise ValueError(f"{e.name}: settings changed since the cached dataset was built; run with --rebuild")
    if meta["sha256"] != file_sha256(dataset_path(e.name)):
        raise ValueError(f"{e.name}: the cached dataset file changed since it was built; run with --rebuild")


def load_or_build(e: Experiment, workers: int = 1, rebuild: bool = False, progress=None) -> pd.DataFrame:
    from .universe import load_universe

    path = dataset_path(e.name)
    symbols = e.symbols or ([] if e.builder is not None else load_universe())
    fp = fingerprint(e, symbols)
    if path.exists() and not rebuild:
        _check_cached(e, fp)
        return pd.read_parquet(path)
    if e.builder is not None:
        ds = e.builder(e, workers=workers, progress=progress)
        DATASET_DIR.mkdir(parents=True, exist_ok=True)
        ds.to_parquet(path)
        _write_meta(e, fp)
        return ds
    ds = build_dataset(
        e.start,
        e.end,
        symbols,
        e.strategies(),
        progress=progress,
        cost=e.cost,
        baseline_draws=e.baseline_draws,
        workers=workers,
        **({"exit_policy": e.exit_policy} if e.exit_policy is not None else {}),
    )
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    ds.to_parquet(path)
    _write_meta(e, fp)
    return ds


def log_result(e: Experiment, s: dict, include_holdout: bool) -> None:
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    new = not LOG_FILE.exists()
    with LOG_FILE.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["run_at", "git", "experiment", "period", "holdout", "setups", "trades", "trades_per_day",
                        "gross_r", "cost_r", "net_r", "net_ci_lo", "net_ci_hi", "baseline_r", "edge_r",
                        "edge_ci_lo", "edge_ci_hi", "months_positive", "description"])
        b = s.get("baseline", {})
        ed = s.get("edge_vs_baseline", {})
        w.writerow([
            datetime.now().isoformat(timespec="seconds"), _git_sha(), e.name, f"{s['period'][0]}..{s['period'][1]}",
            include_holdout, s["setups"], s["net"]["n"], round(s["trades_per_day"], 2),
            round(s["gross_r"], 4), round(s["cost_r"], 4), round(s["net"]["avg"], 4),
            round(s["net"]["ci_lo"], 4), round(s["net"]["ci_hi"], 4),
            round(b.get("avg", float("nan")), 4), round(ed.get("avg", float("nan")), 4),
            round(ed.get("ci_lo", float("nan")), 4), round(ed.get("ci_hi", float("nan")), 4),
            s["months_positive"], e.description,
        ])


def run(name: str, workers: int = 1, rebuild: bool = False, include_holdout: bool = False, progress=None):
    if name not in REGISTRY:
        raise KeyError(f"Unknown experiment {name!r}. Known: {', '.join(REGISTRY)}")
    e = REGISTRY[name]
    ds = load_or_build(e, workers=workers, rebuild=rebuild, progress=progress)
    s = summarize(ds, include_holdout=include_holdout)
    built = built_at_revision(name)
    note = f" [dataset built at {built}]" if built and built != _git_sha() else ""
    log_result(replace(e, description=e.description + note), s, include_holdout)
    return e, ds, s


def _load_track_modules() -> None:
    """Each research track registers its experiments in its own module, research/exp_<track>.py,
    so parallel branches never edit the same file. They are imported here automatically."""
    import importlib
    import pkgutil

    from . import __name__ as pkg, __path__ as pkg_path

    for m in pkgutil.iter_modules(pkg_path):
        if m.name.startswith("exp_"):
            importlib.import_module(f"{pkg}.{m.name}")


_load_track_modules()
