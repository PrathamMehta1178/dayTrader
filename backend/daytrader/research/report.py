"""Standard research report: net-of-cost results with honest uncertainty.

- Everything is measured in net R (after next-bar entry and costs) unless stated.
- 95% confidence intervals use a cluster bootstrap by trading day: whole days are resampled,
  because setups on the same day are correlated (they share the market's mood).
- The locked holdout (HOLDOUT_START onward) is excluded unless explicitly requested. Look at it
  once, at the end, for a candidate that already passes on dev.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

HOLDOUT_START = date(2026, 10, 1)
N_BOOT = 1000


def _day(ds: pd.DataFrame) -> pd.Series:
    return pd.to_datetime(ds["timestamp"]).dt.tz_convert("America/New_York").dt.date


def split_holdout(ds: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = _day(ds)
    return ds[d < HOLDOUT_START], ds[d >= HOLDOUT_START]


def bootstrap_ci(values: np.ndarray, days: np.ndarray, n_boot: int = N_BOOT, seed: int = 0) -> tuple[float, float]:
    """95% CI of the mean, resampling whole days with replacement."""
    mask = ~np.isnan(values)
    values, days = values[mask], days[mask]
    if len(values) < 2:
        return (float("nan"), float("nan"))
    uniq, inv = np.unique(days, return_inverse=True)
    sums = np.bincount(inv, weights=values)
    counts = np.bincount(inv)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    means = sums[idx].sum(1) / counts[idx].sum(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def _block(ds: pd.DataFrame, col: str = "net_r") -> dict:
    v = ds[col].to_numpy(dtype=float)
    days = _day(ds).to_numpy()
    traded = ~np.isnan(v)
    lo, hi = bootstrap_ci(v, days)
    out = {
        "n": int(traded.sum()),
        "avg": float(np.nanmean(v)) if traded.any() else float("nan"),
        "ci_lo": lo,
        "ci_hi": hi,
    }
    return out


def summarize(ds: pd.DataFrame, include_holdout: bool = False) -> dict:
    if not include_holdout:
        ds, _ = split_holdout(ds)
    ds = ds.copy()
    days = _day(ds)
    traded = ds[ds["net_r"].notna()]
    n_days = days.nunique()
    s: dict = {
        "period": (str(days.min()), str(days.max())) if len(ds) else ("", ""),
        "sessions": int(n_days),
        "setups": int(len(ds)),
        "skipped": ds["skip_reason"].value_counts().to_dict() if "skip_reason" in ds else {},
        "trades_per_day": len(traded) / n_days if n_days else float("nan"),
        "hit_rate": float((traded["net_outcome"] == "target").mean()) if len(traded) else float("nan"),
        "gross_r": float(traded["r_multiple"].mean()) if len(traded) else float("nan"),
        "cost_r": float(traded["cost_r"].mean()) if len(traded) else float("nan"),
        "net": _block(ds, "net_r"),
    }
    if "baseline_net_r" in ds:
        s["baseline"] = _block(ds, "baseline_net_r")
        ds["edge_vs_baseline"] = ds["net_r"] - ds["baseline_net_r"]
        s["edge_vs_baseline"] = _block(ds, "edge_vs_baseline")
    s["by_strategy"] = {k: _block(g) for k, g in ds.groupby("strategy")}
    s["by_side"] = {k: _block(g) for k, g in ds.groupby("side")}
    month = pd.to_datetime(ds["timestamp"]).dt.tz_convert("America/New_York").dt.strftime("%Y-%m")
    by_month = traded.groupby(month[traded.index])["net_r"].mean()
    s["by_month"] = by_month.round(4).to_dict()
    s["months_positive"] = f"{int((by_month > 0).sum())}/{len(by_month)}"
    half = pd.to_datetime(ds["timestamp"]).dt.tz_convert("America/New_York").apply(lambda t: f"{t.year}H{1 if t.month <= 6 else 2}")
    s["by_half"] = {k: _block(g) for k, g in ds.groupby(half)}
    return s


def fmt_block(b: dict) -> str:
    if b["n"] == 0:
        return "n=0"
    return f"{b['avg']:+.3f}R [{b['ci_lo']:+.3f}, {b['ci_hi']:+.3f}] n={b['n']}"


def print_summary(s: dict, console=None, title: str = "") -> None:
    from rich.console import Console
    from rich.table import Table

    console = console or Console()
    console.rule(title or "Research report (dev period, net of costs)")
    console.print(
        f"{s['period'][0]} .. {s['period'][1]}  |  {s['sessions']} sessions  |  {s['setups']} setups  |  "
        f"{s['trades_per_day']:.1f} trades/day  |  hit rate {s['hit_rate']:.1%}"
    )
    console.print(f"gross {s['gross_r']:+.3f}R  -  cost {s['cost_r']:.3f}R  =  net [bold]{fmt_block(s['net'])}[/]")
    if "baseline" in s:
        console.print(f"random-entry baseline {fmt_block(s['baseline'])}")
        console.print(f"edge vs baseline      [bold]{fmt_block(s['edge_vs_baseline'])}[/]")
    console.print(f"months positive: {s['months_positive']}")
    t = Table(header_style="bold")
    t.add_column("group")
    t.add_column("net R [95% CI]")
    for name, key in (("strategy", "by_strategy"), ("side", "by_side"), ("half-year", "by_half")):
        for k, b in s[key].items():
            t.add_row(f"{name}: {k}", fmt_block(b))
    console.print(t)
    if s.get("skipped"):
        console.print(f"[dim]skipped (no fill): {s['skipped']}[/]")
