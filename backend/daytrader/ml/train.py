"""Walk-forward training and honest evaluation of the setup scorer.

Protocol (all splits by trading day, never shuffled):
0. Drop the locked research holdout (report.HOLDOUT_START onward). Never used, not even for step 5.
1. Hold out the last `test_frac` of days as a TEST set. Nothing below looks at it until step 4.
2. Split the remaining DEV days into `n_folds` + 1 consecutive blocks. For each fold k, train on
   blocks [0..k] and predict block k+1 → out-of-sample (OOS) predictions for most of DEV.
3. Pick the expected-R threshold that maximizes the mean realized R of selected OOS setups,
   requiring enough selected trades to mean something.
4. Train on all DEV, predict TEST, report AUC and realized R of selected vs. all setups.
5. Train the production model on DEV + TEST with the same settings and threshold.

Score: the model predicts p = P(target before stop). Expected R ≈ p·RR − (1 − p), where RR is
the setup's reward:risk. Time exits make this approximate, which is why the threshold is chosen
on realized R, not on the formula.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from ..research.report import HOLDOUT_START, split_holdout
from .calibration import reliability
from .dataset import feature_matrix

PARAMS = dict(
    n_estimators=300,
    learning_rate=0.03,
    num_leaves=15,
    min_child_samples=40,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    verbose=-1,
    random_state=7,
)
THRESHOLDS = [round(x, 2) for x in np.arange(-0.3, 0.81, 0.05)]


def expected_r(p: np.ndarray, rr: np.ndarray) -> np.ndarray:
    return p * rr - (1 - p)


def fit(X: pd.DataFrame, y: pd.Series) -> lgb.LGBMClassifier:
    m = lgb.LGBMClassifier(**PARAMS)
    m.fit(X, y)
    return m


def _days(ds: pd.DataFrame) -> np.ndarray:
    return pd.to_datetime(ds["timestamp"]).dt.tz_convert("America/New_York").dt.date.to_numpy()


def _summary(r: pd.Series, hit: pd.Series) -> dict:
    return {
        "n": int(len(r)),
        "hit_rate": float(hit.mean()) if len(r) else float("nan"),
        "avg_r": float(r.mean()) if len(r) else float("nan"),
        "total_r": float(r.sum()),
    }


def pick_threshold(exp_r: np.ndarray, realized: np.ndarray, min_n: int) -> tuple[float, list[dict]]:
    table = []
    best, best_val = None, -np.inf
    for t in THRESHOLDS:
        sel = exp_r >= t
        n = int(sel.sum())
        avg = float(realized[sel].mean()) if n else float("nan")
        table.append({"threshold": t, "n": n, "avg_r": avg})
        if n >= min_n and avg > best_val:
            best, best_val = t, avg
    return (best if best is not None else THRESHOLDS[0]), table


@dataclass
class TrainReport:
    n_rows: int
    dev_days: tuple[str, str]
    test_days: tuple[str, str]
    threshold: float
    oos_auc: float
    test_auc: float
    test_all: dict
    test_selected: dict
    by_strategy: dict
    threshold_table: list[dict] = field(default_factory=list)
    test_calibration: dict | None = None  # P(target first) vs what happened, on TEST
    test_predictions: pd.DataFrame | None = None

    def to_dict(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k not in ("test_predictions",)}
        return d


def walk_forward(ds: pd.DataFrame, test_frac: float = 0.2, n_folds: int = 4) -> tuple[TrainReport, lgb.LGBMClassifier]:
    ds, _ = split_holdout(ds)
    if ds.empty:
        raise ValueError(f"no setups before the locked holdout ({HOLDOUT_START})")
    ds = ds.sort_values("timestamp").reset_index(drop=True)
    X, y = feature_matrix(ds), ds["hit_target"].astype(int)
    rr, realized = ds["x_reward_risk"].to_numpy(), ds["r_multiple"].to_numpy()
    days = _days(ds)
    uniq = np.array(sorted(set(days)))
    n_test = max(1, int(round(len(uniq) * test_frac)))
    dev_days, test_days = uniq[:-n_test], uniq[-n_test:]
    dev = np.isin(days, dev_days)
    test = np.isin(days, test_days)

    # 2. walk-forward OOS predictions on DEV
    blocks = np.array_split(dev_days, n_folds + 1)
    oos_p = np.full(len(ds), np.nan)
    for k in range(n_folds):
        tr = np.isin(days, np.concatenate(blocks[: k + 1]))
        va = np.isin(days, blocks[k + 1])
        if y[tr].nunique() < 2 or va.sum() == 0:
            continue
        oos_p[va] = fit(X[tr], y[tr]).predict_proba(X[va])[:, 1]
    has = ~np.isnan(oos_p)
    oos_auc = float(roc_auc_score(y[has], oos_p[has])) if y[has].nunique() > 1 else float("nan")

    # 3. threshold on OOS realized R
    oos_er = expected_r(oos_p[has], rr[has])
    min_n = max(30, int(0.1 * has.sum()))
    threshold, table = pick_threshold(oos_er, realized[has], min_n)

    # 4. honest test
    m_dev = fit(X[dev], y[dev])
    p_test = m_dev.predict_proba(X[test])[:, 1]
    er_test = expected_r(p_test, rr[test])
    test_auc = float(roc_auc_score(y[test], p_test)) if y[test].nunique() > 1 else float("nan")
    t = ds[test].assign(p=p_test, exp_r=er_test)
    sel = t[t["exp_r"] >= threshold]
    by_strategy = {
        s: {"all": _summary(g["r_multiple"], g["hit_target"]),
            "selected": _summary(g[g["exp_r"] >= threshold]["r_multiple"], g[g["exp_r"] >= threshold]["hit_target"])}
        for s, g in t.groupby("strategy")
    }

    report = TrainReport(
        n_rows=len(ds),
        dev_days=(str(dev_days[0]), str(dev_days[-1])),
        test_days=(str(test_days[0]), str(test_days[-1])),
        threshold=threshold,
        oos_auc=oos_auc,
        test_auc=test_auc,
        test_all=_summary(t["r_multiple"], t["hit_target"]),
        test_selected=_summary(sel["r_multiple"], sel["hit_target"]),
        by_strategy=by_strategy,
        threshold_table=table,
        test_calibration=reliability(p_test, y[test]),
        test_predictions=t[["symbol", "strategy", "side", "timestamp", "p", "exp_r", "r_multiple", "hit_target"]],
    )

    # 5. production model on everything
    final = fit(X, y)
    return report, final
