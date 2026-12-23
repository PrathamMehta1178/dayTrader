"""R6b analysis: is the RSI(2) long edge real, or market drift? (issue #52; tests in exp_r6b.py)

Works on the daily datasets built by research/daily.py (rows carry entry/exit day, entry/exit kind
and bps returns). Adds, per trade, SPY's return over the same window and a causal beta, then
summarizes in R and in bps with day- and week-clustered bootstrap CIs.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import date

import numpy as np
import pandas as pd

from .report import bootstrap_ci, split_holdout

MARKET = "SPY"
BETA_WINDOW = 250
BETA_MIN_OBS = 120


# ---------------------------------------------------------------------------------------------
# Market-adjusted returns
# ---------------------------------------------------------------------------------------------
def beta_series(close: pd.Series, mkt_close: pd.Series, window: int = BETA_WINDOW, min_obs: int = BETA_MIN_OBS) -> pd.Series:
    """Rolling beta of daily close-to-close returns vs the market. The value at day t uses returns
    through t-1 only (known before a 15:50 decision on day t)."""
    r = close.pct_change()
    m = mkt_close.reindex(close.index).pct_change()
    cov = r.rolling(window, min_periods=min_obs).cov(m)
    var = m.rolling(window, min_periods=min_obs).var()
    return (cov / var).shift(1)


def _daily_price(daily: pd.DataFrame, day: pd.Timestamp, kind: str) -> float:
    col = "open" if kind == "open" else "close"
    try:
        return float(daily.at[day, col])
    except KeyError:
        return float("nan")


def first_touch(bars: pd.DataFrame, stop: float, side: str) -> pd.Timestamp | None:
    """Start time of the first 1-min bar whose range reaches the stop."""
    if bars is None or bars.empty:
        return None
    hit = bars["low"] <= stop if side == "long" else bars["high"] >= stop
    return bars.index[hit.to_numpy()][0] if hit.any() else None


def _minute_price_at(bars: pd.DataFrame, ts: pd.Timestamp) -> float:
    """Close of the last market bar starting at or before ts."""
    if bars is None or bars.empty:
        return float("nan")
    sel = bars[bars.index <= ts]
    return float(sel["close"].iat[-1]) if len(sel) else float(bars["open"].iat[0])


def add_market_returns(
    ds: pd.DataFrame,
    frames: dict[str, pd.DataFrame],
    market: str = MARKET,
    minute_loader: Callable[[str, date], pd.DataFrame] | None = None,
) -> pd.DataFrame:
    """Add mkt_bps (market return over the trade's exact window), beta, excess_bps (net - mkt),
    excess_beta_bps (net - beta x mkt), excess_r (excess_beta in R) and mkt_approx (True when an
    intraday stop exit was priced at the market's close for lack of minute data).

    `frames` maps symbol -> daily OHLC frame (index = session timestamps, as in the dataset's
    entry_day/exit_day) and must contain `market`."""
    ds = ds.copy()
    mkt = frames[market]
    betas = {s: (pd.Series(1.0, index=f.index) if s == market else beta_series(f["close"], mkt["close"])) for s, f in frames.items()}
    out = {k: np.full(len(ds), np.nan) for k in ("mkt_bps", "beta")}
    approx = np.zeros(len(ds), dtype=bool)
    for k, (_, r) in enumerate(ds.iterrows()):
        if not np.isfinite(r.get("net_r", np.nan)):
            continue
        sym, side = r["symbol"], r["side"]
        p0 = _daily_price(mkt, r["entry_day"], r["entry_kind"])
        if r["exit_kind"] == "stop":
            p1 = float("nan")
            if minute_loader is not None:
                d = r["exit_day"].date()
                try:
                    ts = first_touch(minute_loader(sym, d), r["stop"], side)
                    if ts is not None:
                        p1 = _minute_price_at(minute_loader(market, d), ts)
                except Exception:  # no minute data for that day: fall back to the close
                    p1 = float("nan")
            if not np.isfinite(p1):
                p1, approx[k] = _daily_price(mkt, r["exit_day"], "close"), True
        else:
            p1 = _daily_price(mkt, r["exit_day"], r["exit_kind"])
        sign = 1.0 if side == "long" else -1.0
        out["mkt_bps"][k] = sign * (p1 / p0 - 1) * 1e4
        sig_day = pd.Timestamp(pd.Timestamp(r["timestamp"]).date(), tz=r["entry_day"].tz)
        b = betas.get(sym)
        out["beta"][k] = float(b.get(sig_day, np.nan)) if b is not None else np.nan
    ds["mkt_bps"] = out["mkt_bps"]
    ds["beta"] = out["beta"]
    ds["mkt_approx"] = approx
    ds["excess_bps"] = ds["net_bps"] - ds["mkt_bps"]
    beta = ds["beta"].fillna(1.0)  # too little history for a beta (young names): beta 1
    ds["excess_beta_bps"] = ds["net_bps"] - beta * ds["mkt_bps"]
    risk_frac = ds["risk"] / ds["entry"]
    ds["excess_r"] = ds["excess_beta_bps"] / 1e4 / risk_frac
    if "baseline_net_bps" in ds:
        ds["edge_bps"] = ds["net_bps"] - ds["baseline_net_bps"]
        ds["edge_r"] = ds["net_r"] - ds["baseline_net_r"]
    return ds


# ---------------------------------------------------------------------------------------------
# Summary statistics
# ---------------------------------------------------------------------------------------------
def _days(ds: pd.DataFrame) -> pd.Series:
    return pd.to_datetime(ds["timestamp"]).dt.tz_convert("America/New_York").dt.date


def _weeks(ds: pd.DataFrame) -> np.ndarray:
    t = pd.to_datetime(ds["timestamp"]).dt.tz_convert("America/New_York")
    iso = t.dt.isocalendar()
    return (iso["year"].astype(int) * 100 + iso["week"].astype(int)).to_numpy()


def stat(ds: pd.DataFrame, col: str) -> dict:
    """Mean of `col` over trades with 95% CIs clustered by signal day and by calendar week."""
    v = ds[col].to_numpy(dtype=float)
    ok = np.isfinite(v)
    if ok.sum() < 2:
        return {"n": int(ok.sum()), "avg": float(np.nanmean(v)) if ok.any() else np.nan,
                "lo": np.nan, "hi": np.nan, "wlo": np.nan, "whi": np.nan}
    lo, hi = bootstrap_ci(v, _days(ds).to_numpy())
    wlo, whi = bootstrap_ci(v, _weeks(ds))
    return {"n": int(ok.sum()), "avg": float(v[ok].mean()), "lo": lo, "hi": hi, "wlo": wlo, "whi": whi}


def months_positive(ds: pd.DataFrame, col: str) -> str:
    t = ds[ds[col].notna()]
    m = pd.to_datetime(t["timestamp"]).dt.tz_convert("America/New_York").dt.strftime("%Y-%m")
    by = t.groupby(m)[col].mean()
    return f"{int((by > 0).sum())}/{len(by)}"


def by_half(ds: pd.DataFrame, col: str) -> dict[str, float]:
    t = ds[ds[col].notna()]
    ts = pd.to_datetime(t["timestamp"]).dt.tz_convert("America/New_York")
    h = ts.dt.year.astype(str) + "H" + np.where(ts.dt.month <= 6, "1", "2")
    return t.groupby(h)[col].mean().to_dict()


def describe(ds: pd.DataFrame) -> dict:
    """Everything one table row needs (trades only; holdout rows are dropped)."""
    ds, _ = split_holdout(ds)
    t = ds[ds["net_r"].notna()]
    d = {
        "trades": len(t),
        "net_r": stat(t, "net_r"),
        "gross_bps": float(t["gross_bps"].mean()),
        "cost_bps": float(t["cost_bps"].mean()),
        "net_bps": stat(t, "net_bps"),
        "days_held": float(t["days_held"].mean()),
        "months_net": months_positive(t, "net_r"),
        "halves_net": by_half(t, "net_bps"),
    }
    if "mkt_bps" in t:
        d |= {
            "mkt_bps": float(t["mkt_bps"].mean()),
            "beta": float(t["beta"].mean()),
            "excess_bps": stat(t, "excess_bps"),
            "excess_beta_bps": stat(t, "excess_beta_bps"),
            "excess_r": stat(t, "excess_r"),
            "months_excess": months_positive(t, "excess_beta_bps"),
            "halves_excess": by_half(t, "excess_beta_bps"),
            "mkt_approx": float(t["mkt_approx"].mean()),
        }
    if "edge_bps" in t:
        d |= {"edge_r": stat(t, "edge_r"), "edge_bps": stat(t, "edge_bps")}
    return d


# ---------------------------------------------------------------------------------------------
# Survivorship proxies (T4)
# ---------------------------------------------------------------------------------------------
def start_of_period_stats(frames: dict[str, pd.DataFrame], as_of: date, lookback: int = 252) -> pd.DataFrame:
    """Per symbol, from data on or before `as_of` only: trailing `lookback`-session return and the
    median daily dollar volume of the calendar year of `as_of`. NaN when the history is too short."""
    rows = {}
    cut = pd.Timestamp(as_of, tz="America/New_York")
    for s, f in frames.items():
        h = f[f.index <= cut]
        ret = float(h["close"].iat[-1] / h["close"].iat[-1 - lookback] - 1) if len(h) > lookback else np.nan
        yr = h[h.index.year == as_of.year]
        dv = float((yr["close"] * yr["volume"]).median()) if len(yr) >= 200 else np.nan
        rows[s] = {"ret": ret, "dollar_vol": dv}
    return pd.DataFrame.from_dict(rows, orient="index")


def period_return(frames: dict[str, pd.DataFrame], start: date, end: date) -> pd.Series:
    """Buy-and-hold return from the first close on/after start to the last close on/before end
    (uses data from the period itself: a diagnostic, not a tradable filter)."""
    lo, hi = pd.Timestamp(start, tz="America/New_York"), pd.Timestamp(end, tz="America/New_York")
    out = {}
    for s, f in frames.items():
        c = f["close"][(f.index >= lo) & (f.index <= hi)]
        out[s] = float(c.iat[-1] / c.iat[0] - 1) if len(c) > 1 else np.nan
    return pd.Series(out)


def terciles(values: pd.Series) -> pd.Series:
    """'low' / 'mid' / 'high' by tercile of the finite values; 'young' where NaN."""
    v = values.dropna()
    q = pd.qcut(v.rank(method="first"), 3, labels=["low", "mid", "high"]).astype(str)
    return q.reindex(values.index).fillna("young")


# ---------------------------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------------------------
def _ci(s: dict, fmt: str = "{:+.3f}", week: bool = False) -> str:
    lo, hi = (s["wlo"], s["whi"]) if week else (s["lo"], s["hi"])
    if not np.isfinite(s["avg"]):
        return "n/a"
    return f"{fmt.format(s['avg'])} [{fmt.format(lo)}, {fmt.format(hi)}]"


def _halves(h: dict[str, float]) -> str:
    return f"{sum(v > 0 for v in h.values())}/{len(h)}"


def table_main(rows: list[tuple[str, dict]]) -> str:
    """Harness metrics in R and bps."""
    out = [
        "| experiment | trades | net R [95% CI, day] | gross bps | cost bps | net bps [95% CI, week] | edge vs random R [CI, week] | edge vs random bps | months + | half-years + | days held |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, d in rows:
        edge_r = _ci(d["edge_r"], week=True) if "edge_r" in d else "n/a"
        edge_b = f"{d['edge_bps']['avg']:+.1f}" if "edge_bps" in d else "n/a"
        out.append(
            f"| {name} | {d['trades']:,} | {_ci(d['net_r'])} | {d['gross_bps']:+.1f} | {d['cost_bps']:.1f} | "
            f"{_ci(d['net_bps'], '{:+.1f}', week=True)} | {edge_r} | {edge_b} | {d['months_net']} | "
            f"{_halves(d['halves_net'])} | {d['days_held']:.1f} |"
        )
    return "\n".join(out)


def table_market(rows: list[tuple[str, dict]]) -> str:
    """Market-adjusted metrics (T1)."""
    out = [
        "| experiment | trades | net bps | SPY same window bps | avg beta | excess bps (beta 1) [CI, week] | excess bps (beta-adj) [CI, day] | [CI, week] | excess R (beta-adj) [CI, week] | months + (excess) | half-years + (excess) |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, d in rows:
        e = d["excess_beta_bps"]
        out.append(
            f"| {name} | {d['trades']:,} | {d['net_bps']['avg']:+.1f} | {d['mkt_bps']:+.1f} | {d['beta']:.2f} | "
            f"{_ci(d['excess_bps'], '{:+.1f}', week=True)} | {_ci(e, '{:+.1f}')} | [{e['wlo']:+.1f}, {e['whi']:+.1f}] | "
            f"{_ci(d['excess_r'], week=True)} | {d['months_excess']} | {_halves(d['halves_excess'])} |"
        )
    return "\n".join(out)


def table_halves(rows: list[tuple[str, dict]]) -> str:
    keys = sorted({k for _, d in rows for k in d["halves_net"]})
    out = ["| experiment | " + " | ".join(keys) + " |", "|---|" + "---|" * len(keys)]
    for name, d in rows:
        cells = []
        for k in keys:
            n = d["halves_net"].get(k, np.nan)
            x = d.get("halves_excess", {}).get(k, np.nan)
            cells.append(f"{n:+.0f} / {x:+.0f}" if np.isfinite(n) else "")
        out.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(out)


# ---------------------------------------------------------------------------------------------
# Runner (`daytrader research r6b`)
# ---------------------------------------------------------------------------------------------
def _frames_for(e, symbols: list[str]) -> dict[str, pd.DataFrame]:
    from .daily import load_archive_frame, load_daily_frame

    loader = load_archive_frame if "archive" in e.tags else load_daily_frame
    return {s: loader(s, e.start, e.end) for s in sorted(set(symbols) | {MARKET})}


def _minute_loader():
    from functools import lru_cache

    from ..data.historical import get_bars

    @lru_cache(maxsize=4096)
    def load(sym: str, d: date) -> pd.DataFrame:
        return get_bars(sym, d, d)

    return load


def run_all(progress=None) -> str:
    """Run every pre-registered R6b experiment through the harness (each run is logged in
    docs/experiments.csv), add market-adjusted returns and return the markdown report."""
    from . import exp_r6b as X
    from .experiments import REGISTRY
    from .experiments import run as run_experiment

    minutes = _minute_loader()
    results: dict[str, tuple[pd.DataFrame, dict]] = {}
    frames_cache: dict[str, dict[str, pd.DataFrame]] = {}
    for name in X.ALL:
        if progress:
            progress(f"{name}: building / loading")
        e, ds, _ = run_experiment(name, progress=(lambda s, n=name: progress(f"{n}: {s}")) if progress else None)
        frames = _frames_for(e, ds["symbol"].unique().tolist())
        frames_cache[name] = frames
        if progress:
            progress(f"{name}: market-adjusting {int(ds['net_r'].notna().sum())} trades")
        ds = add_market_returns(ds, frames, minute_loader=None if "archive" in e.tags else minutes)
        results[name] = (ds, describe(ds))

    md = []
    grid_rows = [(f"rsi<{int(t)} {x} ({X.GRID[(t, x)]})", results[X.GRID[(t, x)]][1])
                 for t in X.GRID_THRESHOLDS for x in ("open", "moc", "moc2")]
    md += ["### T1 / T5: grid on 109 names (dev 2024-01..2026-09); main cell = rsi<10 moc", "", table_main(grid_rows), "",
           table_market(grid_rows), "", "Half-years, net bps / beta-adjusted excess bps:", "", table_halves(grid_rows), ""]

    idx_rows = [(n, results[n][1]) for n in ("r6b-idx-moc", "r6b-idx-open")]
    for n in ("r6b-idx-moc", "r6b-idx-open"):
        ds = results[n][0]
        idx_rows += [(f"  {n} {s}", describe(g)) for s, g in ds.groupby("symbol")]
    md += ["### T2: indices, dev period", "", table_main(idx_rows), "", table_market(idx_rows), ""]

    hist_rows = []
    for t in X.GRID_THRESHOLDS:
        n = X.HIST[t]
        hist_rows.append((n, results[n][1]))
        hist_rows += [(f"  {n} {s}", describe(g)) for s, g in results[n][0].groupby("symbol")]
    md += ["### T3: indices, pre-dev archive 2016-11..2023-12 (next-open rule)", "", table_main(hist_rows), "",
           table_market(hist_rows), "", "Half-years, net bps / beta-adjusted excess bps:", "",
           table_halves([r for r in hist_rows if not r[0].startswith("  ")]), ""]

    main_ds = results[X.MAIN][0]
    e_main = REGISTRY[X.MAIN]
    fr = frames_cache[X.MAIN]
    start_stats = start_of_period_stats({s: f for s, f in fr.items()}, date(2023, 12, 29))
    dev_ret = period_return(fr, e_main.start, e_main.end)
    slices = {
        "S1 trailing 12m return at 2023-12-29": terciles(start_stats["ret"]),
        "S2 2023 median dollar volume": terciles(start_stats["dollar_vol"]),
        "S3 dev-period buy-and-hold return (look-ahead diagnostic)": terciles(dev_ret),
    }
    surv_rows = [("all (main cell)", describe(main_ds))]
    for label, groups in slices.items():
        g = main_ds["symbol"].map(groups)
        for k in ("low", "mid", "high", "young"):
            sub = main_ds[g == k]
            if sub["net_r"].notna().sum() >= 2:
                surv_rows.append((f"{label}: {k} ({sub['symbol'].nunique()} names)", describe(sub)))
    md += ["### T4: survivorship proxies (slices of the main cell)", "", table_main(surv_rows), "", table_market(surv_rows), ""]

    t = main_ds[main_ds["net_r"].notna()]
    md += [f"Main cell: exits {t['exit_kind'].value_counts().to_dict()}; SPY priced at the close for "
           f"{int(t['mkt_approx'].sum())} intraday stop exits without minute data."]
    return "\n".join(md)
