"""R8 (issue #72): stay in the S&P 500, tune to those stocks, train on years of data.

Written and committed BEFORE any R8 dataset was built or any result seen (see git history).
Plumbing: research/universe_sp500.py (point-in-time members + GICS sector), data/historical.py
(minute archive 2016-2023, one parquet per symbol-year), research/r8.py (builder, fast labels,
behaviour features). Run: `daytrader research r8-build`, then `daytrader research r8-report`.

PERIODS (strict)
- DISCOVERY 2016-01-04 .. 2021-12-31: everything is designed, tuned, trained and chosen here.
- CHECK     2022-01-03 .. 2023-12-29: one frozen look per pre-registered config.
- CONFIRM   2024-01-02 .. 2026-09-30 (the existing dev period): only configs that pass CHECK,
            frozen. Built on demand (`r8-build --spec confirm`); not built otherwise.
- HOLDOUT   2026-10-01 onward: never loaded (r8.load_bars refuses). If a config passes
            CONFIRM, R8 stops and reports; the main session decides on the holdout.

UNIVERSE: every S&P 500 member on each day (point in time, ~505 names a day, 814 membership
intervals since 2015). A setup counts only if its symbol was a member that day. Names Alpaca has
no bars for are missing; `research sp500-coverage` reports how many (remaining survivorship).

MEASUREMENT (all hypotheses)
- Net R after next-bar-open entry and costs (DEFAULT_COST: max(2 bps, 10% of 1-min ATR) a side;
  target exits free), 95% CI from a day-clustered bootstrap. Also bps of position value: gross
  bps = gross R x stop distance %, net bps = net R x stop distance %, cost = gross - net.
- Stops: the R1 cost floor, WiderStops(StopParams(max_cost_r=0.05)) (ORB keeps its R multiple,
  VWAP keeps the VWAP target), so cost is <= 0.05R on a stopped trade.
- Months positive, half-years positive, random-entry baseline (3 draws, at/after the signal).

MULTIPLE TESTING. Looks taken on CHECK (or used for selection) are counted up front:
  H1  2 configs + per strategy 18 subgroups on CHECK (11 sectors, 2 trend, 3 vol, 2 years) = 38
  H2  3 models;  H3  1 model
  H4  297 grid cells (27 per sector x 11, discovery selection) + 11 per-sector frozen + 1 pooled = 309
  N_TESTS = 351. Bonferroni bar: a result clears it only if mean - z x SE > 0 with
  z = Phi^-1(1 - 0.025 / 351) = 3.80 (SE = day-bootstrap standard error). Reported next to the
  plain 95% CI for every row. Every config is logged in docs/experiments.csv.

PASS RULE ON CHECK (pre-registered; a config needs ALL of them to go to CONFIRM)
  net R >= +0.10 with the 95% CI excluding 0, >= 300 trades, positive in >= 2/3 of months and in
  >= 3 of the 4 half-years, net bps > 0, and the Bonferroni lower bound (N = 351) > 0.
  CONFIRM uses the same bar (Bonferroni over the configs that reach it).

HYPOTHESES AND PREDICTIONS (2026-12-24)
H1 Rules on the point-in-time S&P 500. ORB (15-min range, rel-vol >= 1.5, 2R) and VWAP reversion,
   current rules + the cost floor, on DISCOVERY and CHECK, split by year, sector and market regime
   (SPY trend: prior close above its 50-day SMA or not; SPY volatility tercile: 20-day realized
   vol of daily returns through the prior day, tercile cut points fixed on DISCOVERY days).
   Prediction: like R1 on 109 names: ORB net about -0.02 to -0.05R (gross about 0 to +0.03R,
   cost ~0.04R), VWAP about -0.04 to -0.06R, in both periods; no sector or regime cell clears
   the Bonferroni bar; sector differences flip sign between DISCOVERY and CHECK.
H2 A net-R LightGBM (Huber regression on net R, ml/netr.NET_PARAMS, 3 seeds, features =
   ml.features.FEATURES) on the H1 setups (ORB + VWAP pooled). Walk-forward on DISCOVERY
   (5 consecutive day blocks, 4 folds, 5-day embargo) gives out-of-sample scores; the selection
   threshold is picked on those (netr.pick_threshold, keep >= 10%); one model fit on all of
   DISCOVERY (minus the last 5 days) scores CHECK once. Three versions:
     H2a pooled; H2b one model per sector; H2c pooled + 11 sector one-hot features.
   Reported on CHECK: AUC (net R > 0), rank IC (Spearman score vs net R), net R by score decile,
   selected trades (threshold) with the full stats. Prediction: AUC 0.50-0.55, rank IC < 0.05,
   selected net R < 0; H2b no better than H2a (fewer rows per model), H2c within +-0.005 AUC.
H3 Causal per-stock behaviour features, each from the stock's OWN prior sessions only
   (r8.behaviour_daily / r8.own_netr; tested for causality):
     b_orb_ft    share of the prior 120 sessions' first 15-min OR breakouts still beyond the
                 level at the close (>= 20 breakouts)
     b_range_med median daily range %, prior 120 sessions
     b_beta      beta of daily returns to SPY, prior 120 sessions
     b_gap_fill  share of prior-120-session gaps >= 0.5% that touched the prior close (>= 10 gaps)
     b_own_netr  mean net R of the stock's own same-strategy setups in the prior 250 calendar
                 days (>= 10 setups; same-day setups excluded)
   Added to H2a (same protocol). "Adds skill" = CHECK AUC(H3) - AUC(H2a) >= +0.01 with its 95%
   day-bootstrap CI excluding 0 AND rank IC higher AND top-decile net R higher. (The +0.01 floor
   was added after a synthetic-noise smoke test of this code gave a CI excluding 0 at +0.005.)
   Prediction: AUC gain < 0.01 with the CI including 0.
H4 Per-sector ORB tuning on DISCOVERY only. Grid: opening range 5 / 15 / 30 min x rel-volume
   >= 1.2 / 1.5 / 2.0 x target 1.5R / 2R / 3R (27 cells; other ORB rules and the cost floor
   unchanged), per sector (11). Per sector, the cell with the highest DISCOVERY mean net R among
   cells with >= 100 DISCOVERY trades is frozen (a sector with none is dropped). CHECK: the frozen
   per-sector configs pooled into one book (the tested config) and each sector alone.
   Prediction: DISCOVERY winners look positive (selection bias); CHECK pooled net about -0.02 to
   -0.05R, CI including or below 0; fewer than 3 of 11 sectors positive on CHECK by more than
   their CI half-width.

VERDICT RULES
- "edge, go to CONFIRM": any config passes the CHECK rule above. Then CONFIRM, frozen; if it also
  passes, STOP and report (no holdout look from R8).
- "no edge": nothing passes CHECK (expected).
- H3 "behaviour features add skill" is reported separately (skill is not profit).

RESULTS (2026-12-24, added after the runs; details in docs/RESEARCH.md "R8 summary", tables in
docs/r8_report.md). 306 configs logged.
H1: ORB disc -0.054R [-0.069, -0.041], check -0.046R [-0.079, -0.014]; VWAP disc -0.046R, check
    -0.049R; gross ~0 bps everywhere, cost 3-4 bps; no year, sector or regime cell near the bar.
H2: check AUC 0.530 / 0.527 / 0.530 (pooled / per-sector / one-hot), rank IC ~+0.037, net R flat
    by decile; selected trades -0.117 / -0.047 / -0.141R, CIs include 0.
H3: AUC gain -0.0002 [-0.0008, +0.0006]: behaviour features add no skill.
H4: every sector's best discovery cell was negative; frozen book on check -0.043R [-0.066, -0.020].
Verdict by the rules above: NO EDGE. Nothing went to CONFIRM; the holdout was not touched.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
from scipy.stats import norm

from ..ml.features import FEATURES
from .experiments import Experiment, log_result, register
from .r8 import BEHAVIOUR_FEATURES, CHECK, CONFIRM, DISCOVERY, BuildSpec, load_built, own_netr
from .report import N_BOOT, bootstrap_ci, summarize
from .universe_sp500 import SECTORS, sector_of

N_TESTS = 351
Z_BONF = float(norm.ppf(1 - 0.025 / N_TESTS))
ARCHIVE_SPEC = BuildSpec("archive", DISCOVERY[0], CHECK[1])
CONFIRM_SPEC = BuildSpec("confirm", CONFIRM[0], CONFIRM[1])
SECTOR_FEATURES = [f"sec_{k}" for k in range(len(SECTORS))]
MODEL_SEEDS = (0, 1, 2)
N_FOLDS, EMBARGO_DAYS = 4, 5
MIN_DISC_TRADES = 100
STRATS = {"orb": "orb", "vwap": "vwap_reversion"}


def adjusted_lower(v: np.ndarray, days: np.ndarray, n_tests: int = N_TESTS, n_boot: int = N_BOOT, seed: int = 0) -> float:
    """Bonferroni lower bound: mean - z(0.025 / n_tests) x day-clustered bootstrap SE."""
    v, days = np.asarray(v, float), np.asarray(days)
    ok = ~np.isnan(v)
    v, days = v[ok], days[ok]
    if len(v) < 2:
        return float("nan")
    uniq, inv = np.unique(days, return_inverse=True)
    sums, counts = np.bincount(inv, weights=v), np.bincount(inv)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    se = float((sums[idx].sum(1) / counts[idx].sum(1)).std())
    z = float(norm.ppf(1 - 0.025 / n_tests))
    return float(v.mean() - z * se)


# ---------------------------------------------------------------------------------------------
# Dataset preparation
# ---------------------------------------------------------------------------------------------
def period_of(days: pd.Series) -> pd.Series:
    d = pd.to_datetime(days).dt.date
    out = pd.Series("", index=days.index)
    out[(d >= DISCOVERY[0]) & (d <= DISCOVERY[1])] = "disc"
    out[(d >= CHECK[0]) & (d <= CHECK[1])] = "check"
    out[(d >= CONFIRM[0]) & (d <= CONFIRM[1])] = "confirm"
    return out


def regimes(days: pd.Series) -> pd.DataFrame:
    """SPY trend (prior close > its 50-day SMA) and volatility tercile (20-day realized vol of
    daily returns through the prior day; cut points from DISCOVERY days)."""
    from ..data.daily import get_daily_bars, get_daily_bars_archive

    spy = get_daily_bars_archive("SPY", date(2015, 1, 1), date(2023, 12, 29))
    if days.max() > date(2023, 12, 29):
        spy = pd.concat([spy, get_daily_bars("SPY", date(2024, 1, 2), CONFIRM[1])])
    c = spy["close"]
    trend = (c.shift(1) > c.rolling(50).mean().shift(1))
    vol = c.pct_change().rolling(20).std().shift(1) * np.sqrt(252) * 100
    by_day = pd.DataFrame({"spy_trend_up": trend, "spy_vol20": vol})
    by_day.index = by_day.index.date
    disc = by_day[(by_day.index >= DISCOVERY[0]) & (by_day.index <= DISCOVERY[1])]["spy_vol20"]
    q1, q2 = disc.quantile([1 / 3, 2 / 3])
    by_day["spy_vol_tercile"] = np.where(by_day["spy_vol20"] <= q1, "low", np.where(by_day["spy_vol20"] <= q2, "mid", "high"))
    return by_day.reindex(pd.to_datetime(days).dt.date.to_numpy()).set_axis(days.index)


def enrich(ds: pd.DataFrame) -> pd.DataFrame:
    ds = ds.copy()
    ds["day"] = pd.to_datetime(ds["day"]).dt.date
    ds["period"] = period_of(ds["day"])
    ds["year"] = pd.to_datetime(ds["day"]).dt.year
    sec = {s: sector_of(s) for s in ds["symbol"].unique()}
    ds["sector"] = ds["symbol"].map(sec)
    if "risk_pct" not in ds:
        ds["risk_pct"] = (ds["entry"] - ds["stop"]).abs() / ds["entry"] * 100
    ds["gross_bps"] = ds["r_multiple"] * ds["risk_pct"] * 100
    ds["net_bps"] = ds["net_r"] * ds["risk_pct"] * 100
    ds["cost_bps"] = ds["gross_bps"] - ds["net_bps"]
    ds = pd.concat([ds, regimes(ds["day"])], axis=1)
    return ds


def add_model_columns(ds: pd.DataFrame) -> pd.DataFrame:
    ds = ds.copy()
    ds["b_own_netr"] = own_netr(ds)
    for f in BEHAVIOUR_FEATURES:
        ds[f"x_{f}"] = ds[f]
    for k, s in enumerate(SECTORS):
        ds[f"x_sec_{k}"] = (ds["sector"] == s).astype(float)
    return ds


_CACHE: dict = {}


def archive_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    if "a" not in _CACHE:
        ds = load_built(ARCHIVE_SPEC.name)
        grid = load_built(ARCHIVE_SPEC.name, grid=True)
        _CACHE["a"] = (add_model_columns(enrich(ds)), enrich(grid))
    return _CACHE["a"]


# ---------------------------------------------------------------------------------------------
# Stats
# ---------------------------------------------------------------------------------------------
def describe(ds: pd.DataFrame) -> dict:
    t = ds[ds["net_r"].notna()]
    days = t["day"].to_numpy()
    if len(t) < 2:
        return {"n": len(t)}
    v = t["net_r"].to_numpy(float)
    lo, hi = bootstrap_ci(v, days)
    month = pd.to_datetime(t["day"]).dt.strftime("%Y-%m")
    bm = t.groupby(month)["net_r"].mean()
    half = pd.to_datetime(t["day"]).apply(lambda x: f"{x.year}H{1 if x.month <= 6 else 2}")
    bh = t.groupby(half)["net_r"].mean()
    out = {
        "n": int(len(t)), "net": float(v.mean()), "lo": lo, "hi": hi,
        "gross": float(t["r_multiple"].mean()), "cost": float(t["cost_r"].mean()),
        "gross_bps": float(t["gross_bps"].mean()), "cost_bps": float(t["cost_bps"].mean()),
        "net_bps": float(t["net_bps"].mean()),
        "months": f"{int((bm > 0).sum())}/{len(bm)}", "months_frac": float((bm > 0).mean()),
        "halves": f"{int((bh > 0).sum())}/{len(bh)}", "halves_pos": int((bh > 0).sum()), "halves_n": len(bh),
        "bonf_lo": adjusted_lower(v, days),
    }
    if "baseline_net_r" in t:
        e = (t["net_r"] - t["baseline_net_r"]).to_numpy(float)
        elo, ehi = bootstrap_ci(e, days)
        out.update(edge=float(np.nanmean(e)), edge_lo=elo, edge_hi=ehi)
    return out


def passes(s: dict) -> bool:
    return bool(
        s.get("n", 0) >= 300 and s["net"] >= 0.10 and s["lo"] > 0 and s["months_frac"] >= 2 / 3
        and s["halves_pos"] >= 3 and s["net_bps"] > 0 and s["bonf_lo"] > 0
    )


def row_md(label: str, s: dict, extra: str = "") -> str:
    if s.get("n", 0) < 2:
        return f"| {label} | {s.get('n', 0)} | n/a | | | | | | |{extra}"
    edge = f"{s['edge']:+.3f} [{s['edge_lo']:+.3f}, {s['edge_hi']:+.3f}]" if "edge" in s else ""
    return (f"| {label} | {s['n']:,} | {s['net']:+.3f} [{s['lo']:+.3f}, {s['hi']:+.3f}] | {s['bonf_lo']:+.3f} | "
            f"{s['gross_bps']:+.1f} / {s['cost_bps']:.1f} / {s['net_bps']:+.1f} | {s['months']} | {s['halves']} | {edge} |"
            f"{' PASS' if passes(s) else ''}{extra}")


TABLE_HEAD = ("| config | trades | net R [95% CI] | Bonferroni lower (N=351) | bps gross / cost / net | months + | "
              "half-years + | edge vs random [CI] |\n|---|---|---|---|---|---|---|---|")


def _log(name: str, description: str, ds: pd.DataFrame, tags: list[str]) -> None:
    """Log one config through the harness (docs/experiments.csv)."""
    e = Experiment(name, description, tags=["r8"] + tags)
    if ds["net_r"].notna().sum() == 0:
        return
    log_result(e, summarize(ds.assign(timestamp=ds["timestamp"])), include_holdout=False)


# ---------------------------------------------------------------------------------------------
# H1
# ---------------------------------------------------------------------------------------------
H1_DESC = {
    "orb": "R8 H1: ORB (15-min OR, relvol>=1.5, 2R) + R1 cost-floor stops on the point-in-time S&P 500",
    "vwap": "R8 H1: VWAP reversion (current rules) + R1 cost-floor stops on the point-in-time S&P 500",
}


def _h1_subset(strat: str, period: str):
    def b(e, workers=1, progress=None):
        ds, _ = archive_data()
        return ds[(ds["strategy"] == STRATS[strat]) & (ds["period"] == period)].reset_index(drop=True)

    return b


for _s in STRATS:
    for _p, _range in (("disc", DISCOVERY), ("check", CHECK)):
        register(Experiment(f"r8-h1-{_s}-{_p}", f"{H1_DESC[_s]} ({_p} {_range[0]}..{_range[1]})",
                            builder=_h1_subset(_s, _p), start=_range[0], end=_range[1], tags=["r8", "h1"]))


def run_h1(log: bool = True) -> tuple[str, list[tuple[str, dict]]]:
    ds, _ = archive_data()
    md, checks = [], []
    for s, strat in STRATS.items():
        sub = ds[ds["strategy"] == strat]
        md += [f"#### H1 {s}", "", TABLE_HEAD]
        for p in ("disc", "check"):
            part = sub[sub["period"] == p]
            st = describe(part)
            md.append(row_md(f"{s} {p} (all)", st))
            if p == "check":
                checks.append((f"r8-h1-{s}-check", st))
            if log:
                _log(f"r8-h1-{s}-{p}", f"{H1_DESC[s]} ({p})", part, ["h1"])
        for col, label in (("year", "year"), ("sector", "sector"), ("spy_trend_up", "SPY trend up"),
                           ("spy_vol_tercile", "SPY vol tercile")):
            for p in ("disc", "check"):
                part = sub[sub["period"] == p]
                for k, g in part.groupby(col):
                    st = describe(g)
                    md.append(row_md(f"{s} {p} {label}={k}", st))
                    if p == "check":
                        checks.append((f"r8-h1-{s}-check {label}={k}", st))
        md.append("")
    return "\n".join(md), checks


# ---------------------------------------------------------------------------------------------
# H2 / H3: models trained on DISCOVERY, scored on CHECK
# ---------------------------------------------------------------------------------------------
def model_run(ds: pd.DataFrame, features: list[str], group: str | None = None, seeds=MODEL_SEEDS,
              n_folds: int = N_FOLDS, embargo: int = EMBARGO_DAYS, score_periods=("check",)) -> dict:
    """Walk-forward OOS on DISCOVERY (threshold), one DISCOVERY fit scores the other periods.
    group: column to fit one model per value of (per-sector)."""
    from ..ml.netr import NET_PARAMS, Variant, fit_predict, pick_threshold

    d = ds[ds["net_r"].notna()].sort_values("timestamp")
    disc = d[d["period"] == "disc"]
    test = d[d["period"].isin(score_periods)]
    params = dict(NET_PARAMS, n_jobs=2)
    v = Variant("r8", target="net_reg", features=features, seeds=tuple(seeds), params=params)
    oos = pd.Series(np.nan, index=disc.index)
    score = pd.Series(np.nan, index=test.index)
    groups = [None] if group is None else sorted(d[group].dropna().unique())
    for g in groups:
        dg = disc if g is None else disc[disc[group] == g]
        tg = test if g is None else test[test[group] == g]
        days = np.array(sorted(set(dg["day"])))
        blocks = np.array_split(days, n_folds + 1)
        dday = dg["day"].to_numpy()
        for k in range(n_folds):
            tr_days = np.concatenate(blocks[: k + 1])[:-embargo]
            tr, va = dg[np.isin(dday, tr_days)], dg[np.isin(dday, blocks[k + 1])]
            raw, _, _ = fit_predict(v, tr, va)
            oos.loc[va.index] = raw
        if len(tg):
            raw, _, _ = fit_predict(v, dg[np.isin(dday, days[:-embargo])], tg)
            score.loc[tg.index] = raw
    has = oos.notna()
    thr, keep, table = pick_threshold(oos[has].to_numpy(), disc.loc[has, "net_r"].to_numpy(),
                                      max(100, int(0.1 * has.sum())))
    return {"oos": oos, "score": score, "threshold": thr, "keep_frac": keep, "table": table, "test": test, "disc": disc}


def skill(t: pd.DataFrame, score: pd.Series) -> dict:
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score

    ok = score.notna()
    y = (t.loc[ok, "net_r"] > 0).astype(int)
    auc = float(roc_auc_score(y, score[ok])) if y.nunique() > 1 else float("nan")
    ic = float(spearmanr(score[ok], t.loc[ok, "net_r"]).statistic)
    dec = pd.qcut(score[ok].rank(method="first"), 10, labels=False)
    by_dec = t.loc[ok].groupby(dec.to_numpy())["net_r"].agg(["mean", "size"])
    return {"auc": auc, "ic": ic, "deciles": by_dec}


def auc_diff_ci(t: pd.DataFrame, a: pd.Series, b: pd.Series, n_boot: int = 300, seed: int = 0) -> tuple[float, float, float]:
    """AUC(a) - AUC(b) on the same rows, 95% CI from resampling whole days."""
    from sklearn.metrics import roc_auc_score

    ok = a.notna() & b.notna()
    y = (t.loc[ok, "net_r"] > 0).astype(int).to_numpy()
    sa, sb = a[ok].to_numpy(), b[ok].to_numpy()
    days = t.loc[ok, "day"].to_numpy()
    uniq, inv = np.unique(days, return_inverse=True)
    rows_by_day = [np.flatnonzero(inv == k) for k in range(len(uniq))]
    point = roc_auc_score(y, sa) - roc_auc_score(y, sb)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        idx = np.concatenate([rows_by_day[k] for k in rng.integers(0, len(uniq), len(uniq))])
        if len(np.unique(y[idx])) < 2:
            continue
        out.append(roc_auc_score(y[idx], sa[idx]) - roc_auc_score(y[idx], sb[idx]))
    lo, hi = np.percentile(out, [2.5, 97.5])
    return float(point), float(lo), float(hi)


H2_VARIANTS = {
    "r8-h2a-pooled": ("R8 H2a: pooled net-R LightGBM (FEATURES), trained on 2016-2021, selected trades on 2022-23",
                      lambda: list(FEATURES), None),
    "r8-h2b-per-sector": ("R8 H2b: one net-R LightGBM per GICS sector (FEATURES), selected trades on 2022-23",
                          lambda: list(FEATURES), "sector"),
    "r8-h2c-sector-onehot": ("R8 H2c: pooled net-R LightGBM + sector one-hot, selected trades on 2022-23",
                             lambda: list(FEATURES) + SECTOR_FEATURES, None),
    "r8-h3-behaviour": ("R8 H3: H2a + causal per-stock behaviour features (b_*), selected trades on 2022-23",
                        lambda: list(FEATURES) + BEHAVIOUR_FEATURES, None),
}


def run_models(log: bool = True, progress=print) -> tuple[str, list[tuple[str, dict]], dict]:
    ds, _ = archive_data()
    md = ["| model | CHECK trades scored | AUC | rank IC | threshold keep (disc OOS) | net R by decile (1 = lowest score .. 10) |",
          "|---|---|---|---|---|---|"]
    sel_rows, checks, runs = [], [], {}
    for name, (desc, feats, group) in H2_VARIANTS.items():
        progress(f"{name}: training")
        r = model_run(ds, feats(), group)
        runs[name] = r
        t, sc = r["test"], r["score"]
        sk = skill(t, sc)
        dec = " ".join(f"{m:+.3f}" for m in sk["deciles"]["mean"])
        md.append(f"| {name} | {int(sc.notna().sum()):,} | {sk['auc']:.3f} | {sk['ic']:+.3f} | {r['keep_frac']:.0%} | {dec} |")
        sel = t[(sc >= r["threshold"]).to_numpy()]
        st = describe(sel)
        sel_rows.append(row_md(f"{name} selected (CHECK)", st))
        checks.append((name, st))
        runs[name]["skill"] = sk
        if log:
            _log(name, desc, sel, ["h2" if "h2" in name else "h3"])
    a, b = runs["r8-h3-behaviour"], runs["r8-h2a-pooled"]
    d, lo, hi = auc_diff_ci(a["test"], a["score"], b["score"])
    top_a = a["skill"]["deciles"]["mean"].iloc[-1]
    top_b = b["skill"]["deciles"]["mean"].iloc[-1]
    adds = d >= 0.01 and lo > 0 and a["skill"]["ic"] > b["skill"]["ic"] and top_a > top_b
    md += ["", TABLE_HEAD, *sel_rows, "",
           f"H3 vs H2a on CHECK: AUC difference {d:+.4f} [{lo:+.4f}, {hi:+.4f}], rank IC {a['skill']['ic']:+.3f} vs "
           f"{b['skill']['ic']:+.3f}, top-decile net R {top_a:+.3f} vs {top_b:+.3f}: behaviour features "
           f"{'ADD' if adds else 'do not add'} out-of-sample skill (pre-registered rule)."]
    return "\n".join(md), checks, runs


# ---------------------------------------------------------------------------------------------
# H4: per-sector ORB grid
# ---------------------------------------------------------------------------------------------
def cell_name(sector: str, L: int, t: float, rr: float) -> str:
    return f"r8-h4-{sector.lower().replace(' ', '_')}-or{L}-rv{t:g}-rr{rr:g}"


def run_h4(log: bool = True) -> tuple[str, list[tuple[str, dict]]]:
    _, grid = archive_data()
    cells = ["or_minutes", "min_rvol", "rr"]
    disc = grid[grid["period"] == "disc"]
    check = grid[grid["period"] == "check"]
    picks, md, checks = {}, [], []
    tbl = ["| sector | DISCOVERY pick (OR / rel-vol / target) | disc trades | disc net R | cells with >= 100 trades |",
           "|---|---|---|---|---|"]
    for sec in SECTORS:
        ds_sec = disc[disc["sector"] == sec]
        best = None
        n_ok = 0
        for key, g in ds_sec.groupby(cells):
            n = int(g["net_r"].notna().sum())
            if log:
                _log(cell_name(sec, *key), f"R8 H4 grid cell, DISCOVERY, sector {sec}: OR {key[0]} min, "
                     f"relvol >= {key[1]}, target {key[2]}R, cost-floor stops", g, ["h4", "grid"])
            if n >= MIN_DISC_TRADES:
                n_ok += 1
                m = float(g["net_r"].mean())
                if best is None or m > best[1]:
                    best = (key, m, n)
        if best is None:
            tbl.append(f"| {sec} | none | | | 0 |")
            continue
        picks[sec] = best[0]
        tbl.append(f"| {sec} | {best[0][0]} / {best[0][1]:g} / {best[0][2]:g}R | {best[2]:,} | {best[1]:+.3f} | {n_ok} |")
    md += tbl + ["", TABLE_HEAD]
    book = []
    for sec, key in picks.items():
        g = check[(check["sector"] == sec) & (check["or_minutes"] == key[0]) & (check["min_rvol"] == key[1]) & (check["rr"] == key[2])]
        book.append(g)
        st = describe(g)
        md.append(row_md(f"H4 {sec} frozen (CHECK)", st))
        checks.append((f"r8-h4-frozen-{sec}", st))
    book = pd.concat(book) if book else check.iloc[0:0]
    st = describe(book)
    md.append(row_md("**H4 pooled frozen book (CHECK)**", st))
    checks.append(("r8-h4-frozen-check", st))
    if log:
        _log("r8-h4-frozen-check", "R8 H4: per-sector ORB cells frozen on 2016-2021, pooled book on 2022-23", book, ["h4"])
    # sanity: the default cell (15 / 1.5 / 2R) pooled must match H1 ORB
    ref = disc[(disc["or_minutes"] == 15) & (disc["min_rvol"] == 1.5) & (disc["rr"] == 2.0)]
    md += ["", f"Sanity: grid cell 15 / 1.5 / 2R on DISCOVERY, all sectors: {describe(ref).get('n', 0):,} trades, "
           f"net {describe(ref).get('net', float('nan')):+.3f}R (must equal H1 ORB disc)."]
    return "\n".join(md), checks


def run_all(progress=print, log: bool = True) -> str:
    progress("loading archive dataset")
    archive_data()
    progress("H1")
    h1, c1 = run_h1(log)
    progress("H4")
    h4, c4 = run_h4(log)
    progress("H2/H3")
    hm, cm, _ = run_models(log, progress=progress)
    passed = [n for n, s in c1 + c4 + cm if s.get("n", 0) >= 2 and passes(s)]
    looks = len(c1) + len(c4) + len(cm)
    verdict = (f"PASSED CHECK: {', '.join(passed)} -> CONFIRM (frozen) next" if passed else
               "Nothing passes the pre-registered CHECK rule: no edge.")
    return "\n".join([f"### R8 results (looks on CHECK counted here: {looks}; pre-registered N = {N_TESTS})", "",
                      "### H1", h1, "### H4", h4, "", "### H2 / H3", hm, "", f"**Verdict:** {verdict}"])
