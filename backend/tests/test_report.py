import numpy as np
import pandas as pd

from daytrader.research.report import HOLDOUT_START, bootstrap_ci, split_holdout, summarize


def _ds(n_days=60, per_day=5, mean=0.1, seed=0, start="2026-06-01"):
    rng = np.random.default_rng(seed)
    rows = []
    for d in pd.bdate_range(start, periods=n_days):
        for k in range(per_day):
            r = rng.normal(mean, 1.0)
            rows.append({
                "timestamp": pd.Timestamp(f"{d.date()} 10:{k:02d}", tz="America/New_York"),
                "strategy": "s", "side": "long" if k % 2 else "short",
                "net_r": r, "r_multiple": r + 0.05, "cost_r": 0.05,
                "net_outcome": "target" if r > 0 else "stop", "skip_reason": None,
                "baseline_net_r": rng.normal(-0.2, 1.0),
            })
    return pd.DataFrame(rows)


def test_bootstrap_ci_covers_mean():
    ds = _ds()
    v = ds["net_r"].to_numpy()
    days = ds["timestamp"].dt.date.to_numpy()
    lo, hi = bootstrap_ci(v, days)
    assert lo < v.mean() < hi
    assert hi - lo < 0.5


def test_holdout_is_excluded_by_default():
    ds = _ds(n_days=150, start="2026-06-01")
    dev, hold = split_holdout(ds)
    assert dev["timestamp"].dt.date.max() < HOLDOUT_START <= hold["timestamp"].dt.date.min()
    s = summarize(ds)
    assert s["period"][1] < str(HOLDOUT_START)
    s_all = summarize(ds, include_holdout=True)
    assert s_all["setups"] == len(ds)


def test_summary_fields_and_edge():
    s = summarize(_ds(mean=0.3))
    assert s["edge_vs_baseline"]["avg"] > 0.3
    assert set(s["by_side"]) == {"long", "short"}
    assert abs(s["cost_r"] - 0.05) < 1e-9
