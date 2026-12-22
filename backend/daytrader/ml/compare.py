"""R4 variant comparison: every model variant on one dataset, net of costs, dev period only.

    uv run python -m daytrader.ml.compare exp_baseline [--out results.json] [--workers 6]

Pre-registered (written and committed before any variant was run on the full-universe dataset):
- Variant list is fixed below (8 variants). Every one is reported, including the losers.
- Expected ranking: net_cls_iso >= net_reg > net_cls > gross_cls.
  * gross_cls (legacy) will select big-RR setups and lose after costs, as in the diagnosis.
  * net_cls_iso should be best: a binary net-R>0 label is far less noisy than a heavy-tailed R
    target, and isotonic calibration on OOS predictions turns its p into expected net R without
    assuming p*RR-(1-p). net_reg (Huber) targets the objective directly but R is bimodal/heavy
    tailed, so expect slightly noisier rankings.
  * net_cls is a pure ranking; its threshold is a quantile, so it should behave like net_cls_iso.
- Regime features should help VWAP reversion (it loses on trend days) by about 0.03-0.05R on the
  selected set; their ablation (the *-base variants) measures that.
- Per-strategy models should not beat one pooled model with the strategy feature (ORB has few
  rows; the pooled model can still split on strategy).
- Expected outcome: the model improves selected vs all by a few hundredths of R, but with all
  setups at about -0.14R net it will NOT lift the selected set to a CI that excludes 0. The model
  is a filter, not a source of edge.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import netr
from .dataset import DATASET_DIR
from .train import PARAMS as LEGACY_PARAMS

LEGACY = {k: v for k, v in LEGACY_PARAMS.items() if k != "random_state"} | {"n_jobs": 1}


def variants() -> list[netr.Variant]:
    all_f, base_f = list(netr.FEATURES), list(netr.BASE_FEATURES)
    return [
        netr.Variant("V1 gross_cls base (legacy)", "gross_cls", base_f, params=dict(LEGACY)),
        netr.Variant("V2 net_cls all", "net_cls", all_f),
        netr.Variant("V3 net_reg all", "net_reg", all_f),
        netr.Variant("V4 net_cls_iso all", "net_cls_iso", all_f),
        netr.Variant("V5 net_cls_iso base", "net_cls_iso", base_f),
        netr.Variant("V6 net_reg base", "net_reg", base_f),
        netr.Variant("V7 net_cls_iso all per-strategy", "net_cls_iso", all_f, per_strategy=True),
        netr.Variant("V8 net_reg all per-strategy", "net_reg", all_f, per_strategy=True),
    ]


def load_with_regime(name: str, workers: int) -> pd.DataFrame:
    """Dataset (holdout already removed) with regime features, cached as <name>-r4regime.parquet."""
    cached = DATASET_DIR / f"{name}-r4regime.parquet"
    if cached.exists():
        return pd.read_parquet(cached)
    from .regime import augment

    ds = netr.dev_only(pd.read_parquet(DATASET_DIR / f"{name}.parquet"))
    done = []
    ds = augment(ds, workers=workers, progress=lambda s: done.append(s) or print(f"  regime {len(done)}: {s}", flush=True))
    ds.to_parquet(cached)
    return ds


def _f(b: dict) -> str:
    return f"{b['avg']:+.3f} [{b['ci_lo']:+.3f}, {b['ci_hi']:+.3f}] n={b['n']}" if b["n"] else "n=0"


def table(reps: list[netr.NetReport]) -> str:
    halves = sorted({h for r in reps for h in r.test["by_half"]})
    oos_halves = sorted({h for r in reps for h in r.oos["by_half"]})
    head = ("| variant | OOS AUC | test AUC | keep | test all net R [CI] | test selected net R [CI] | sel-all [CI] | hit sel | trades/day sel | "
            + " | ".join(f"test sel {h}" for h in halves) + " | " + " | ".join(f"OOS sel {h}" for h in oos_halves) + " | seed std |")
    lines = [head, "|" + "---|" * (head.count("|") - 1)]
    for r in reps:
        t, d = r.test, r.test["sel_minus_all"]
        hs = " | ".join(f"{t['by_half'][h]['selected']['avg']:+.3f} (n={t['by_half'][h]['selected']['n']})" if h in t["by_half"] else "" for h in halves)
        os_ = " | ".join(f"{r.oos['by_half'][h]['selected']['avg']:+.3f}" if h in r.oos["by_half"] else "" for h in oos_halves)
        lines.append(
            f"| {r.variant} | {r.oos_auc:.3f} | {t['auc']:.3f} | {r.keep_frac:.0%} | {_f(t['all'])} | {_f(t['selected'])} | "
            f"{d['avg']:+.3f} [{d['ci_lo']:+.3f}, {d['ci_hi']:+.3f}] | {t['selected']['hit']:.1%} | {t['trades_per_day_sel']:.1f} | {hs} | {os_} | "
            f"{r.seed_spread['std']:.3f} |"
        )
    return "\n".join(lines)


def within_strategy(rep: netr.NetReport, top: float = 0.2) -> dict:
    """Does the score add anything beyond picking the better strategy? Top `top` fraction by
    score inside each strategy (fixed fraction, not tuned) vs that strategy's all, on TEST."""
    tp, out = rep.test_predictions, {}
    for s, g in tp.groupby("strategy"):
        d, r, sc = netr.days_of(g), g["net_r"].to_numpy(), g["score"].to_numpy()
        sel = sc >= np.quantile(sc, 1 - top)
        out[s] = {"top": netr.block(r[sel], d[sel]), "all": netr.block(r, d), "diff": netr.diff_ci(r, sel, d)}
    return out


def strategy_only(rep: netr.NetReport) -> dict:
    """Trivial rule on the same TEST rows: take only one strategy, no model."""
    tp = rep.test_predictions
    d, r = netr.days_of(tp), tp["net_r"].to_numpy()
    return {s: netr.diff_ci(r, (tp["strategy"] == s).to_numpy(), d) for s in sorted(tp["strategy"].unique())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--out", default="")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", default="", help="comma-separated variant prefixes, e.g. V1,V4")
    a = ap.parse_args()
    ds = load_with_regime(a.dataset, a.workers)
    print(f"{len(ds)} dev setups (holdout excluded), {ds['symbol'].nunique()} symbols", flush=True)
    reps = []
    for v in variants():
        if a.only and not any(v.name.startswith(p) for p in a.only.split(",")):
            continue
        print(f"running {v.name} ...", flush=True)
        reps.append(netr.run(ds, v))
    print(table(reps))
    for r in reps:
        st = r.importance_stability
        print(f"\n{r.variant}: importance mean pairwise Spearman across folds {st['mean_pairwise_spearman']:.2f}")
        for x in st["top"]:
            print(f"   {x['feature']:<24} gain {x['mean_gain_share']:.3f}  top-10 in {x['folds_in_top']}/4 folds  mean rank {x['mean_rank']}")
        if r.test_zero_rule:
            z = r.test_zero_rule
            print(f"   rule E[net R] > 0 on test: {_f(z['selected'])}  ({z['trades_per_day_sel']:.1f}/day)")
        for s, b in r.by_strategy.items():
            print(f"   test {s}: all {_f(b['all'])}   selected {_f(b['selected'])}")
        for s, w in within_strategy(r).items():
            x = w["diff"]
            print(f"   within {s}: top 20% by score {_f(w['top'])} vs all {w['all']['avg']:+.3f}  diff {x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]")
    if reps:
        for s, x in strategy_only(reps[0]).items():
            print(f"\ntrivial rule (no model) '{s} only' on TEST: sel-all {x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]")
    if a.out:
        Path(a.out).write_text(json.dumps([r.to_dict() for r in reps], indent=1, default=lambda o: o.item() if isinstance(o, np.generic) else str(o)))


if __name__ == "__main__":
    main()
