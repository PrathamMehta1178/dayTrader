"""R7 runner: build the candidate grid, train the net-R model, evaluate the pre-registered variants.

    uv run --no-sync python -m daytrader.research.r7 --workers 2

Hypotheses and settings live in research/exp_r7.py. Every evaluated variant is logged to
docs/experiments.csv through the harness (experiments.log_result). Dev period only.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from ..ml import netr
from ..ml.grid import R7_FEATURES, build_grid_dataset
from .exp_r7 import R7_END, R7_KEEP_FRACS, R7_MIN_N, R7_N_XS, R7_PARAMS, R7_SEEDS, R7_START, R7_TOPK
from .experiments import DATASET_DIR, REGISTRY, log_result
from .report import HOLDOUT_START, bootstrap_ci, summarize

DATASET = DATASET_DIR / "exp_r7-grid.parquet"
RESULTS = DATASET_DIR / "r7_results.json"
RISK_PCT = 0.5  # per trade, for the portfolio check


def load_or_build(workers: int = 2, rebuild: bool = False) -> pd.DataFrame:
    from .universe import load_universe

    assert R7_END < HOLDOUT_START
    if DATASET.exists() and not rebuild:
        return pd.read_parquet(DATASET)
    t0 = time.time()
    syms = load_universe()
    done = []

    def prog(s):
        done.append(s)
        print(f"[{len(done)}/{len(syms)}] {s} ({time.time() - t0:.0f}s)", flush=True)

    ds = build_grid_dataset(R7_START, R7_END, syms, R7_PARAMS, workers=workers, progress=prog)
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    ds.to_parquet(DATASET)
    return ds


# ------------------------------------------------------------------------------------------------
# selections on the model's TEST period
# ------------------------------------------------------------------------------------------------
def with_slot_baseline(t: pd.DataFrame) -> pd.DataFrame:
    """Random baseline per row: mean net R of every candidate at the same minute and side."""
    t = t.copy()
    t["baseline_net_r"] = t.groupby(["timestamp", "side"])["net_r"].transform("mean")
    return t


def select_abs(t: pd.DataFrame, threshold: float) -> pd.DataFrame:
    return t[t["score"] >= threshold]


def select_xs(t: pd.DataFrame, n: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Each slot: long the n highest (pred_long - pred_short)/2, short the n lowest."""
    piv = t.pivot_table(index=["timestamp", "symbol"], columns="side", values="score", aggfunc="first").dropna()
    piv["dir"] = (piv["long"] - piv["short"]) / 2
    piv = piv.reset_index()
    rk = piv.groupby("timestamp")["dir"]
    piv["hi"] = rk.rank(ascending=False, method="first")
    piv["lo"] = rk.rank(ascending=True, method="first")
    longs = piv[piv["hi"] <= n][["timestamp", "symbol"]].assign(side="long")
    shorts = piv[piv["lo"] <= n][["timestamp", "symbol"]].assign(side="short")
    keys = pd.concat([longs, shorts])
    out = t.merge(keys, on=["timestamp", "symbol", "side"])
    return out, piv


def select_topk(t: pd.DataFrame, threshold: float, k: int) -> pd.DataFrame:
    a = t[t["score"] >= threshold].sort_values(["timestamp", "score"], ascending=[True, False])
    a = a.assign(day=a["timestamp"].dt.date)
    keep = []
    for _, g in a.groupby("day", sort=True):
        seen = set()
        for i, r in zip(g.index, g.itertuples()):
            if r.symbol in seen:
                continue
            seen.add(r.symbol)
            keep.append(i)
            if len(seen) >= k:
                break
    return a.loc[keep].drop(columns="day")


def rank_ic(piv: pd.DataFrame, t: pd.DataFrame) -> dict:
    """Per-slot Spearman of the directional score vs the long candidate's gross R (cost-free
    measure of cross-sectional skill); mean with a day-clustered CI."""
    g = t[t["side"] == "long"][["timestamp", "symbol", "r_multiple"]]
    m = piv.merge(g, on=["timestamp", "symbol"])
    ics = m.groupby("timestamp").apply(
        lambda x: x["dir"].rank().corr(x["r_multiple"].rank()) if len(x) > 5 else np.nan, include_groups=False
    ).dropna()
    days = pd.to_datetime(ics.index).tz_convert("America/New_York").date
    lo, hi = bootstrap_ci(ics.to_numpy(float), np.asarray(days))
    return {"mean": float(ics.mean()), "ci_lo": lo, "ci_hi": hi, "slots": len(ics),
            "share_positive": float((ics > 0).mean())}


def portfolio(sel: pd.DataFrame, n_sessions: int, risk_pct: float = RISK_PCT) -> dict:
    """Fixed-fractional check: each trade risks risk_pct% of start-of-day equity; P&L = net R x risk.
    Ignores buying power and overlap limits (reported trades/day shows how many are concurrent)."""
    if sel.empty:
        return {}
    day_r = sel.groupby(sel["timestamp"].dt.date)["net_r"].sum()
    eq = (1 + day_r * risk_pct / 100).cumprod()
    dd = (eq / eq.cummax() - 1).min()
    daily = day_r * risk_pct / 100
    sharpe = float(daily.mean() / daily.std() * np.sqrt(252)) if daily.std() > 0 else float("nan")
    return {"total_return_pct": float((eq.iloc[-1] - 1) * 100), "max_dd_pct": float(dd * 100),
            "days_traded": len(day_r), "sessions": n_sessions, "pos_days": float((day_r > 0).mean()),
            "sharpe_ann": sharpe}


def deciles(t: pd.DataFrame) -> list[dict]:
    q = pd.qcut(t["score"].rank(method="first"), 10, labels=False)
    g = t.groupby(q).agg(n=("net_r", "size"), score=("score", "mean"), net=("net_r", "mean"), gross=("r_multiple", "mean"))
    return [{"decile": int(i) + 1, **{k: float(v) for k, v in r.items()}} for i, r in g.iterrows()]


def _short(s: dict) -> dict:
    keep = ("period", "sessions", "setups", "trades_per_day", "hit_rate", "gross_r", "cost_r", "net", "baseline",
            "edge_vs_baseline", "by_side", "by_half", "months_positive", "by_month")
    return {k: s[k] for k in keep if k in s}


def main(workers: int = 2, rebuild: bool = False) -> dict:
    t0 = time.time()
    ds = load_or_build(workers, rebuild)
    print(f"dataset: {len(ds):,} candidates, {ds['symbol'].nunique()} symbols ({time.time() - t0:.0f}s)", flush=True)
    res: dict = {}

    # H0 sanity
    s0 = summarize(ds)
    log_result(REGISTRY["r7-grid-all"], s0, False)
    res["H0_all"] = _short(s0)
    print(f"H0 all candidates: gross {s0['gross_r']:+.4f} cost {s0['cost_r']:.4f} net {s0['net']}", flush=True)

    # model
    v = netr.Variant("r7-netreg", target="net_reg", features=list(R7_FEATURES), seeds=R7_SEEDS)
    rep = netr.run(ds, v, min_frac=0.0, min_n=R7_MIN_N, keep_fracs=R7_KEEP_FRACS)
    print(f"model done ({time.time() - t0:.0f}s): threshold {rep.threshold:+.4f} keep {rep.keep_frac}", flush=True)
    res["model"] = {k: v_ for k, v_ in rep.to_dict().items() if k not in ("by_strategy",)}
    res["importance_folds"] = rep.importance_folds.round(4).to_dict()

    cols = ["symbol", "side", "timestamp", "r_multiple", "cost_r", "net_outcome", "skip_reason", "strategy", "entry"]
    preds = rep.test_predictions.drop(columns=["strategy"])
    t = preds.merge(ds[cols], on=["symbol", "side", "timestamp"], how="left", validate="one_to_one")
    t = with_slot_baseline(t)
    n_sessions = t["timestamp"].dt.date.nunique()
    res["test_all"] = _short(summarize(t))
    res["deciles"] = deciles(t)

    a = select_abs(t, rep.threshold)
    sa = summarize(a)
    log_result(REGISTRY["r7-a-abs"], sa, False)
    res["a_abs"] = _short(sa) | {"portfolio": portfolio(a, n_sessions)}

    b, piv = select_xs(t, R7_N_XS)
    sb = summarize(b)
    log_result(REGISTRY["r7-b-xs"], sb, False)
    res["b_xs"] = _short(sb) | {"portfolio": portfolio(b, n_sessions), "rank_ic": rank_ic(piv, t)}

    c = select_topk(t, rep.threshold, R7_TOPK)
    sc = summarize(c)
    log_result(REGISTRY["r7-c-topk3"], sc, False)
    res["c_topk"] = _short(sc) | {"portfolio": portfolio(c, n_sessions)}

    RESULTS.write_text(json.dumps(res, indent=2, default=str))
    print(f"done in {time.time() - t0:.0f}s -> {RESULTS}", flush=True)
    for name, key in (("(a) abs", "a_abs"), ("(b) xs", "b_xs"), ("(c) topk3", "c_topk")):
        r = res[key]
        print(f"{name}: n={r['net']['n']} net {r['net']['avg']:+.4f} [{r['net']['ci_lo']:+.4f}, {r['net']['ci_hi']:+.4f}] "
              f"edge {r['edge_vs_baseline']['avg']:+.4f} [{r['edge_vs_baseline']['ci_lo']:+.4f}, {r['edge_vs_baseline']['ci_hi']:+.4f}] "
              f"months {r['months_positive']} /day {r['trades_per_day']:.2f} port {r['portfolio']}", flush=True)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--build-only", action="store_true")
    a = ap.parse_args()
    if a.build_only:
        d = load_or_build(a.workers, a.rebuild)
        print(f"{len(d):,} candidates")
    else:
        main(a.workers, a.rebuild)
