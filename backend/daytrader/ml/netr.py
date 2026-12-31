"""Net-of-cost scorers (R4): train on what a trade actually earns, not on ideal gross fills.

Targets / scores (one `Variant` each):
- gross_cls   : classifier of gross hit_target, score p*RR-(1-p). The pre-R4 scorer, kept as reference.
- net_cls     : classifier of net_r > 0, score = p (a ranking only).
- net_reg     : Huber regression on net_r, score = predicted net R.
- net_cls_iso : classifier of net_r > 0, then isotonic regression of net_r on the OOS p,
                score = calibrated expected net R (monotone in p, in R units).

Protocol (splits by trading day, never shuffled):
0. The research holdout (report.HOLDOUT_START onward) is dropped before anything else. Never used.
1. The last `test_frac` of the remaining DEV days is the model's TEST set.
2. The other days are split into n_folds+1 consecutive blocks; fold k trains on blocks[0..k]
   (minus `embargo_days` days right before the validation block) and predicts block k+1.
   These walk-forward out-of-sample (OOS) predictions are the only thing used to fit the
   isotonic calibration and to pick the selection threshold.
3. A model trained on all pre-test days (minus the embargo) scores TEST once. TEST is reported:
   AUC of net_r>0, selected vs all net R with day-clustered 95% CI, hit rate, trades/day, by half-year.
Predictions are averaged over `seeds` (bagging); per-seed spread is reported for stability.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score

from ..research.report import N_BOOT, bootstrap_ci, split_holdout
from .calibration import reliability
from .features import FEATURES, REGIME_FEATURES

BASE_FEATURES = [f for f in FEATURES if f not in REGIME_FEATURES]

# More regularized than train.PARAMS: the net signal is weak and noisy.
NET_PARAMS = dict(
    n_estimators=250,
    learning_rate=0.03,
    num_leaves=7,
    min_child_samples=100,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=5.0,
    n_jobs=1,  # many threads are pathologically slow on small data when the CPU is shared
    verbose=-1,
)
KEEP_FRACS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
TARGETS = ("gross_cls", "net_cls", "net_reg", "net_cls_iso")


@dataclass
class Variant:
    name: str
    target: str = "net_cls_iso"
    features: list[str] = field(default_factory=lambda: list(FEATURES))
    per_strategy: bool = False
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    params: dict = field(default_factory=lambda: dict(NET_PARAMS))

    def __post_init__(self) -> None:
        if self.target not in TARGETS:
            raise ValueError(f"unknown target {self.target}")


# ------------------------------------------------------------------------------------------------
# data helpers
# ------------------------------------------------------------------------------------------------
def days_of(ds: pd.DataFrame) -> np.ndarray:
    return pd.to_datetime(ds["timestamp"]).dt.tz_convert("America/New_York").dt.date.to_numpy()


def matrix(ds: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Feature matrix; features missing from an older dataset become NaN columns."""
    cols = {f: (ds[f"x_{f}"] if f"x_{f}" in ds else pd.Series(np.nan, index=ds.index)) for f in features}
    return pd.DataFrame(cols, index=ds.index).astype(float)


def dev_only(ds: pd.DataFrame) -> pd.DataFrame:
    """Drop the locked holdout and setups that never filled (no net R)."""
    dev, _ = split_holdout(ds)
    dev = dev[dev["net_r"].notna()]
    return dev.sort_values("timestamp").reset_index(drop=True)


def label(ds: pd.DataFrame, target: str) -> np.ndarray:
    if target == "gross_cls":
        return ds["hit_target"].astype(int).to_numpy()
    if target == "net_reg":
        return ds["net_r"].to_numpy(dtype=float)
    return (ds["net_r"] > 0).astype(int).to_numpy()


# ------------------------------------------------------------------------------------------------
# fitting
# ------------------------------------------------------------------------------------------------
def _fit_one(target: str, X: pd.DataFrame, y: np.ndarray, seed: int, params: dict):
    p = dict(params, random_state=seed)
    if target == "net_reg":
        m = lgb.LGBMRegressor(objective="huber", alpha=1.0, **p)
    else:
        if len(np.unique(y)) < 2:
            return None
        m = lgb.LGBMClassifier(**p)
    m.fit(X, y)
    return m


def _predict(m, target: str, X: pd.DataFrame) -> np.ndarray:
    if m is None:
        return np.full(len(X), np.nan)
    return m.predict(X) if target == "net_reg" else m.predict_proba(X)[:, 1]


def fit_predict(v: Variant, tr: pd.DataFrame, te: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list]:
    """Raw model output for `te` (seed-averaged) plus per-seed outputs and fitted models.
    Per-strategy variants train one model per strategy."""
    groups = [(None, tr.index, te.index)]
    if v.per_strategy:
        groups = [(s, tr.index[tr["strategy"] == s], te.index[te["strategy"] == s]) for s in sorted(te["strategy"].unique())]
    per_seed = np.full((len(v.seeds), len(te)), np.nan)
    models = []
    pos = pd.Series(np.arange(len(te)), index=te.index)
    for _, tri, tei in groups:
        if len(tei) == 0 or len(tri) < 50:
            continue
        Xtr, ytr = matrix(tr.loc[tri], v.features), label(tr.loc[tri], v.target)
        Xte = matrix(te.loc[tei], v.features)
        for j, seed in enumerate(v.seeds):
            m = _fit_one(v.target, Xtr, ytr, seed, v.params)
            per_seed[j, pos[tei].to_numpy()] = _predict(m, v.target, Xte)
            models.append(m)
    return np.nanmean(per_seed, axis=0) if len(v.seeds) else per_seed, per_seed, models


def raw_to_score(v: Variant, raw: np.ndarray, ds: pd.DataFrame, iso: IsotonicRegression | None) -> np.ndarray:
    if v.target == "gross_cls":
        rr = ds["x_reward_risk"].to_numpy(dtype=float)
        return raw * rr - (1 - raw)
    if v.target == "net_cls_iso" and iso is not None:
        out = np.full(len(raw), np.nan)
        ok = ~np.isnan(raw)
        out[ok] = iso.predict(raw[ok])
        return out
    return raw


def fit_isotonic(raw: np.ndarray, net_r: np.ndarray) -> IsotonicRegression:
    """Monotone map from model output to expected net R, fitted on OOS predictions only.
    Net R is clipped at [-3, 10] so a handful of gap fills cannot dominate a bin."""
    iso = IsotonicRegression(increasing=True, out_of_bounds="clip")
    iso.fit(raw, np.clip(net_r, -3, 10))
    return iso


def importance(models: list, features: list[str]) -> pd.Series:
    imp = np.zeros(len(features))
    for m in models:
        if m is not None:
            g = m.booster_.feature_importance(importance_type="gain")
            imp += g / g.sum() if g.sum() > 0 else 0
    return pd.Series(imp / max(1, len(models)), index=features)


# ------------------------------------------------------------------------------------------------
# metrics
# ------------------------------------------------------------------------------------------------
def diff_ci(net_r: np.ndarray, sel: np.ndarray, days: np.ndarray, n_boot: int = N_BOOT, seed: int = 0) -> tuple[float, float, float]:
    """Selected-minus-all mean net R with a day-clustered bootstrap CI (both means use the same
    resampled days)."""
    uniq, inv = np.unique(days, return_inverse=True)
    s_all, c_all = np.bincount(inv, weights=net_r), np.bincount(inv)
    s_sel = np.bincount(inv, weights=np.where(sel, net_r, 0.0), minlength=len(uniq))
    c_sel = np.bincount(inv, weights=sel.astype(float), minlength=len(uniq))
    if c_sel.sum() == 0:
        return float("nan"), float("nan"), float("nan")
    point = s_sel.sum() / c_sel.sum() - s_all.sum() / c_all.sum()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    with np.errstate(invalid="ignore", divide="ignore"):
        d = s_sel[idx].sum(1) / c_sel[idx].sum(1) - s_all[idx].sum(1) / c_all[idx].sum(1)
    lo, hi = np.nanpercentile(d, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def block(net_r: np.ndarray, days: np.ndarray) -> dict:
    if len(net_r) == 0:
        return {"n": 0, "avg": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"), "hit": float("nan")}
    lo, hi = bootstrap_ci(net_r, days)
    return {"n": int(len(net_r)), "avg": float(net_r.mean()), "ci_lo": lo, "ci_hi": hi, "hit": float((net_r > 0).mean())}


def half_of(days: np.ndarray) -> np.ndarray:
    return np.array([f"{d.year}H{1 if d.month <= 6 else 2}" for d in days])


def evaluate(net_r: np.ndarray, score: np.ndarray, sel: np.ndarray, days: np.ndarray) -> dict:
    n_sessions = len(np.unique(days))
    pos = (net_r > 0).astype(int)
    ok = ~np.isnan(score)
    auc = float(roc_auc_score(pos[ok], score[ok])) if len(np.unique(pos[ok])) > 1 else float("nan")
    rho = float(spearmanr(score[ok], net_r[ok]).statistic) if ok.sum() > 2 else float("nan")
    d, dlo, dhi = diff_ci(net_r, sel, days)
    halves = half_of(days)
    by_half = {
        h: {"all": block(net_r[halves == h], days[halves == h]),
            "selected": block(net_r[(halves == h) & sel], days[(halves == h) & sel])}
        for h in sorted(set(halves))
    }
    return {
        "sessions": n_sessions,
        "auc": auc,
        "spearman": rho,
        "all": block(net_r, days),
        "selected": block(net_r[sel], days[sel]),
        "trades_per_day_all": len(net_r) / n_sessions if n_sessions else float("nan"),
        "trades_per_day_sel": int(sel.sum()) / n_sessions if n_sessions else float("nan"),
        "sel_minus_all": {"avg": d, "ci_lo": dlo, "ci_hi": dhi},
        "by_half": by_half,
    }


def pick_threshold(score: np.ndarray, net_r: np.ndarray, min_n: int,
                   keep_fracs: list[float] | None = None) -> tuple[float, float, list[dict]]:
    """Choose the score cut-off (from OOS score quantiles) that maximizes OOS mean net R,
    with at least `min_n` selected trades. Returns (threshold, keep_frac, table)."""
    ok = ~np.isnan(score)
    s, r = score[ok], net_r[ok]
    table, best = [], (-np.inf, -np.inf, 1.0)
    for q in keep_fracs or KEEP_FRACS:
        t = float(np.quantile(s, 1 - q)) if q < 1 else -np.inf
        sel = s >= t
        n = int(sel.sum())
        avg = float(r[sel].mean()) if n else float("nan")
        table.append({"keep_frac": q, "threshold": t, "n": n, "avg_r": avg})
        if n >= min_n and avg > best[0]:
            best = (avg, t, q)
    return best[1], best[2], table


# ------------------------------------------------------------------------------------------------
# the walk-forward run
# ------------------------------------------------------------------------------------------------
@dataclass
class NetReport:
    variant: str
    target: str
    n_features: int
    per_strategy: bool
    dev_days: tuple[str, str]
    test_days: tuple[str, str]
    n_oos: int
    oos_auc: float
    threshold: float
    keep_frac: float
    threshold_table: list[dict]
    oos: dict  # walk-forward OOS with the chosen threshold (optimistic: threshold picked here)
    test: dict  # honest
    test_zero_rule: dict | None  # calibrated variants: select E[net R] > 0
    by_strategy: dict
    seed_spread: dict
    importance_folds: pd.DataFrame | None = None
    importance_stability: dict | None = None
    iso: dict | None = None
    test_calibration: dict | None = None  # classifiers: predicted probability vs its label, on TEST
    test_predictions: pd.DataFrame | None = None

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if k not in ("test_predictions", "importance_folds")}


def split_days(ds: pd.DataFrame, test_frac: float, n_folds: int):
    days = days_of(ds)
    uniq = np.array(sorted(set(days)))
    n_test = max(1, int(round(len(uniq) * test_frac)))
    dev_days, test_days = uniq[:-n_test], uniq[-n_test:]
    blocks = np.array_split(dev_days, n_folds + 1)
    return days, dev_days, test_days, blocks


def stability(imp: pd.DataFrame, top: int = 10) -> dict:
    """imp: features x folds. Mean pairwise Spearman of importances, and how often each
    feature is in the top `top`."""
    cols = list(imp.columns)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # constant importances (e.g. an unused model) give NaN
        rhos = [spearmanr(imp[a], imp[b]).statistic for i, a in enumerate(cols) for b in cols[i + 1:]]
    ranks = imp.rank(ascending=False)
    in_top = (ranks <= top).sum(axis=1)
    order = imp.mean(axis=1).sort_values(ascending=False)
    return {
        "mean_pairwise_spearman": float(np.nanmean(rhos)) if rhos else float("nan"),
        "top": [
            {"feature": f, "mean_gain_share": round(float(order[f]), 4), "folds_in_top": int(in_top[f]),
             "mean_rank": round(float(ranks.loc[f].mean()), 1)}
            for f in order.index[:top]
        ],
    }


def run(ds: pd.DataFrame, v: Variant, test_frac: float = 0.2, n_folds: int = 4, embargo_days: int = 1,
        min_frac: float = 0.1, min_n: int = 100, keep_fracs: list[float] | None = None) -> NetReport:
    ds = dev_only(ds)
    days, dev_days, test_days, blocks = split_days(ds, test_frac, n_folds)
    net_r = ds["net_r"].to_numpy(dtype=float)

    def train_days(upto: np.ndarray) -> np.ndarray:
        return upto[:-embargo_days] if embargo_days else upto

    # 1. walk-forward OOS on pre-test days
    oos_raw = np.full(len(ds), np.nan)
    imp_cols = {}
    for k in range(n_folds):
        tr = np.isin(days, train_days(np.concatenate(blocks[: k + 1])))
        va = np.isin(days, blocks[k + 1])
        raw, _, models = fit_predict(v, ds[tr], ds[va])
        oos_raw[va] = raw
        imp_cols[f"fold{k + 1}"] = importance(models, v.features)
    has = ~np.isnan(oos_raw)
    imp = pd.DataFrame(imp_cols)

    # 2. calibration + threshold from OOS only
    iso = fit_isotonic(oos_raw[has], net_r[has]) if v.target == "net_cls_iso" else None
    oos_score = raw_to_score(v, oos_raw, ds, iso)
    threshold, keep, table = pick_threshold(oos_score[has], net_r[has], max(min_n, int(min_frac * has.sum())), keep_fracs)
    oos_eval = evaluate(net_r[has], oos_score[has], oos_score[has] >= threshold, days[has])
    pos = (net_r[has] > 0).astype(int)
    oos_auc = float(roc_auc_score(pos, oos_raw[has])) if len(np.unique(pos)) > 1 else float("nan")

    # 3. honest test
    pre = np.isin(days, train_days(dev_days))
    te = np.isin(days, test_days)
    t = ds[te]
    raw_te, per_seed, _ = fit_predict(v, ds[pre], t)
    score_te = raw_to_score(v, raw_te, t, iso)
    sel = score_te >= threshold
    test_eval = evaluate(net_r[te], score_te, sel, days[te])
    zero = None
    if v.target in ("net_cls_iso", "net_reg"):
        zero = evaluate(net_r[te], score_te, score_te > 0, days[te])
    by_strategy = {}
    for s in sorted(t["strategy"].unique()):
        m = (t["strategy"] == s).to_numpy()
        by_strategy[s] = {"all": block(net_r[te][m], days[te][m]), "selected": block(net_r[te][m & sel], days[te][m & sel])}
    seed_avgs = []
    for j in range(per_seed.shape[0]):
        sc = raw_to_score(v, per_seed[j], t, iso)
        sj = sc >= threshold
        seed_avgs.append(float(net_r[te][sj].mean()) if sj.any() else float("nan"))

    return NetReport(
        variant=v.name,
        target=v.target,
        n_features=len(v.features),
        per_strategy=v.per_strategy,
        dev_days=(str(dev_days[0]), str(dev_days[-1])),
        test_days=(str(test_days[0]), str(test_days[-1])),
        n_oos=int(has.sum()),
        oos_auc=oos_auc,
        threshold=float(threshold),
        keep_frac=float(keep),
        threshold_table=table,
        oos=oos_eval,
        test=test_eval,
        test_zero_rule=zero,
        by_strategy=by_strategy,
        seed_spread={"per_seed_selected_avg": seed_avgs, "std": float(np.nanstd(seed_avgs))},
        importance_folds=imp,
        importance_stability=stability(imp),
        iso={"x": iso.X_thresholds_.tolist(), "y": iso.y_thresholds_.tolist()} if iso is not None else None,
        test_calibration=None if v.target == "net_reg" else reliability(raw_te, label(t, v.target)),
        test_predictions=t[["symbol", "strategy", "side", "timestamp", "net_r"]].assign(raw=raw_te, score=score_te, selected=sel),
    )


def fit_final(ds: pd.DataFrame, v: Variant) -> list:
    """Production models on all DEV days (holdout excluded): one per seed. The scorer averages them
    exactly as `fit_predict` does, because the calibration and threshold were chosen on that average."""
    if v.per_strategy:
        raise ValueError("a per-strategy variant cannot be saved: the scorer loads one model for all strategies")
    ds = dev_only(ds)
    X, y = matrix(ds, v.features), label(ds, v.target)
    models = [_fit_one(v.target, X, y, seed, v.params) for seed in v.seeds]
    if not models or any(m is None for m in models):
        raise ValueError("no model to save: no seeds, or only one class in the labels")
    return models
