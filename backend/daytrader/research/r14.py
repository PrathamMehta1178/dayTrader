"""R14 runner: flag the days on which R12's QQQ momentum pays, from what is known at 10:00. Rules: exp_r14.py."""

from __future__ import annotations

import csv
import math
import warnings
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import get_settings
from . import exp_r14 as E
from .experiments import LOG_FILE, _git_sha
from .panel import MARKET, check_no_holdout
from .r12 import PERIODS, daily, load_index, pooled
from .r12_gates import frame

INDEX_DIR = "r14_index"
VIX_FILE = "VIXCLS.csv"
# the end date is in the request itself, so nothing after the dev period is ever sent back
VIX_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=VIXCLS&cosd=2015-06-01&coed=2026-09-30"
FIRST30 = 30  # minutes 09:30..09:59, the bars stamped before 10:00
LATER = ("2022-23", "2024-26")
JUDGE = (date(2022, 1, 3), date(2026, 9, 30))


# ------------------------------------------------------------------------------------------------
# outside data: VIX and breadth
# ------------------------------------------------------------------------------------------------
def cut_vix(raw: str) -> pd.Series:
    """FRED CSV text -> VIX closes by close date, values after the dev period removed."""
    from io import StringIO

    s = pd.read_csv(StringIO(raw), index_col=0, parse_dates=True, na_values=".").iloc[:, 0]
    s = pd.to_numeric(s, errors="coerce").dropna()
    return s[s.index <= pd.Timestamp(E.LAST)].rename("VIXCLS")


def fetch_vix(path: Path | None = None) -> Path:
    """Download VIXCLS once (public, no key, generic client) and save it, cut at the last dev day."""
    import shutil
    import subprocess

    path = path or get_settings().cache_dir / INDEX_DIR / VIX_FILE
    agent = "Mozilla/5.0 (research client)"
    if shutil.which("curl"):  # FRED drops Python's own HTTPS client on this machine; curl gets through
        raw = subprocess.run(["curl", "-sS", "-f", "-m", "180", "-A", agent, VIX_URL], capture_output=True, text=True, check=True).stdout
    else:
        import urllib.request

        with urllib.request.urlopen(urllib.request.Request(VIX_URL, headers={"User-Agent": agent}), timeout=180) as r:  # noqa: S310
            raw = r.read().decode()
    s = cut_vix(raw)
    check_no_holdout(s.index.date)
    path.parent.mkdir(parents=True, exist_ok=True)
    s.to_csv(path, index_label="observation_date")
    return path


def load_vix(path: Path | None = None) -> pd.Series:
    path = path or get_settings().cache_dir / INDEX_DIR / VIX_FILE
    s = pd.read_csv(path, index_col=0, parse_dates=True).iloc[:, 0].dropna()
    check_no_holdout(s.index.date)
    return s.sort_index()


def breadth_at_10(snap: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    """Per session: `breadth` = share of members above their open at 10:00, `covered` = at least 90% of members priced."""
    from .universe_sp500 import member_mask

    check_no_holdout(snap["day"].dt.date.unique())
    days = np.sort(snap["day"].unique())
    syms = sorted(set(history["ticker"]) - {MARKET})
    grid = pd.DataFrame({"symbol": np.repeat(syms, len(days)), "day": np.tile(pd.DatetimeIndex(days).date, len(syms))})
    members = grid[member_mask(grid["symbol"], grid["day"], history).to_numpy()].groupby("day").size()
    s = snap[snap["symbol"] != MARKET]
    s = s[member_mask(s["symbol"], s["day"].dt.date, history).to_numpy()]
    ok = np.isfinite(s["open"].to_numpy(float)) & np.isfinite(s["p1000"].to_numpy(float))
    s = s[ok]
    g = (s["p1000"] > s["open"]).astype(float).groupby(s["day"])
    out = pd.DataFrame({"breadth": g.mean(), "priced": g.size()})
    out["members"] = pd.Series(members.to_numpy(), pd.DatetimeIndex(pd.to_datetime(members.index))).reindex(out.index)
    out["covered"] = out["priced"] >= E.BREADTH_MIN * out["members"]
    return out


# ------------------------------------------------------------------------------------------------
# calendar
# ------------------------------------------------------------------------------------------------
def opex_days(days: pd.DatetimeIndex) -> set[date]:
    """Third Friday of each month, or the session before it when that Friday is a holiday."""
    have = set(days.date)
    out = set()
    for y, m in sorted({(d.year, d.month) for d in days.date}):
        first = date(y, m, 1)
        fri = first + timedelta(days=(4 - first.weekday()) % 7 + 14)
        d = fri
        while d not in have and d >= days[0].date():
            d -= timedelta(days=1)
        if d in have:
            out.add(d)
    return out


def holiday_near(days: pd.DatetimeIndex, short: np.ndarray) -> np.ndarray:
    """Previous or next weekday is a market holiday, or the previous or next session is short."""
    have = set(days.date)
    first, last = days[0].date(), days[-1].date()
    hol = {d.date() for d in pd.bdate_range(first, last) if d.date() not in have}
    prev_wd = (days - pd.offsets.BDay(1)).date
    next_wd = (days + pd.offsets.BDay(1)).date
    near = np.array([p in hol or n in hol for p, n in zip(prev_wd, next_wd)])
    near |= np.r_[False, short[:-1]] | np.r_[short[1:], False]
    return near


# ------------------------------------------------------------------------------------------------
# inputs and targets
# ------------------------------------------------------------------------------------------------
def prior(x, n: int) -> np.ndarray:
    """Mean over the previous n sessions, never today."""
    return pd.Series(np.asarray(x, float)).rolling(n, min_periods=n).mean().shift(1).to_numpy()


def inputs(a: dict, vix: pd.Series | None = None, breadth: pd.Series | None = None) -> pd.DataFrame:
    """One row per session: the inputs of exp_r14, each from bars before 10:00 today or from earlier sessions."""
    days = pd.DatetimeIndex(a["days"])
    check_no_holdout(days.date)
    early = {k: a[k][:, :FIRST30] for k in ("open", "high", "low", "close", "volume")}
    o0 = pd.DataFrame(early["open"]).bfill(axis=1).to_numpy()[:, 0]  # first open before 10:00
    p10 = pd.DataFrame(early["close"]).ffill(axis=1).to_numpy()[:, -1]  # close of the last bar before 10:00
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN rows (missing minutes) give NaN, as intended
        last = pd.DataFrame(a["close"]).ffill(axis=1).to_numpy()[:, -1]
        pc = np.r_[np.nan, last[:-1]]
        hi30, lo30 = np.nanmax(early["high"], 1), np.nanmin(early["low"], 1)
        v30 = np.nansum(early["volume"], 1)
        rng = np.nanmax(a["high"], 1) - np.nanmin(a["low"], 1)
        gap, r30, r30r = o0 / pc - 1, p10 / o0 - 1, (hi30 - lo30) / o0
        f = {"gap": gap, "gap_rel": np.abs(gap) / prior(np.abs(gap), 14), "r30": r30, "r30_rel": np.abs(r30) / prior(np.abs(r30), 14),
             "range_rel": r30r / prior(r30r, 14), "rvol": v30 / prior(v30, 20), "adr14": prior(rng / last, 14)}
        yr = pd.Series(rng).shift(1)
        low7 = yr.rolling(7, min_periods=7).min()
        f["nr7"] = np.where(low7.notna(), (yr <= low7).astype(float), np.nan)
    d = pd.DataFrame(f, index=days)
    dd = days.date
    fomc, cpi, opex = set(E.FOMC), set(E.CPI), opex_days(days)
    d["fomc"] = [float(x in fomc) for x in dd]
    d["cpi"] = [float(x in cpi) for x in dd]
    d["opex"] = [float(x in opex) for x in dd]
    d["monday"] = (days.day_of_week == 0).astype(float)
    d["friday"] = (days.day_of_week == 4).astype(float)
    d["holiday"] = holiday_near(days, a["n"] < 380).astype(float)
    if vix is not None:
        check_no_holdout(vix.index.date)
        k = np.searchsorted(vix.index.values, days.values, side="left") - 1  # the last value dated before today
        d["vix"] = np.where(k >= 0, vix.to_numpy(float)[np.maximum(k, 0)], np.nan)
    else:
        d["vix"] = np.nan
    d["breadth"] = np.nan if breadth is None else breadth.reindex(days).to_numpy(float)
    d["weekday"] = days.day_of_week
    return d


def unit_and_targets(a: dict, t: pd.DataFrame | None = None, cost: float = E.COST) -> pd.DataFrame:
    """`unit` (the rows of exp_r14), `money` (net bps a day, ten clocks) and `plain` (a big move after 10:00)."""
    days = pd.DatetimeIndex(a["days"])
    g = frame(a)
    t = pooled(a) if t is None else t
    cl = g["cl"]
    with np.errstate(invalid="ignore", divide="ignore"):
        after = np.abs(cl[:, -1] / cl[:, FIRST30 - 1] - 1)
        plain = np.where(np.isfinite(g["vol14"]), (after > g["vol14"]).astype(float), np.nan)
    unit = (a["n"] >= 380) & np.isfinite(g["sig"][:, FIRST30 - 1]) & (np.arange(len(days)) >= 15)
    return pd.DataFrame({"unit": unit, "money": daily(t, days, cost=cost).to_numpy(), "plain": plain}, index=days)


def build(a: dict, vix: pd.Series | None, breadth: pd.Series | None, t: pd.DataFrame | None = None) -> pd.DataFrame:
    """The analysis table: unit rows from the first session on which every history-based input exists."""
    d = inputs(a, vix, breadth).join(unit_and_targets(a, t))
    hist = ["gap", "gap_rel", "r30", "r30_rel", "range_rel", "rvol", "adr14", "nr7"]
    ok = d["unit"] & d[hist].notna().all(axis=1)
    start = ok.idxmax() if ok.any() else d.index[-1]
    d = d[d["unit"] & (d.index >= start)].drop(columns="unit")
    check_no_holdout(d.index.date)
    return d


# ------------------------------------------------------------------------------------------------
# statistics
# ------------------------------------------------------------------------------------------------
def period(index: pd.DatetimeIndex, p: str) -> np.ndarray:
    a, b = PERIODS[p]
    return np.asarray((index >= pd.Timestamp(a)) & (index <= pd.Timestamp(b)))


def month_codes(index: pd.DatetimeIndex) -> np.ndarray:
    return np.unique(index.year * 12 + index.month, return_inverse=True)[1]


def month_boot(v, index: pd.DatetimeIndex, n: int = E.BOOT, seed: int = E.SEED) -> np.ndarray:
    """Means of v over n resamples of whole calendar months."""
    v = np.asarray(v, float)
    c = month_codes(index)
    m = c.max() + 1 if len(c) else 0
    if m < 2:
        return np.full(n, np.nan)
    s, k = np.bincount(c, v, m), np.bincount(c, minlength=m)
    r = np.random.default_rng(seed).integers(0, m, (n, m))
    return s[r].sum(1) / k[r].sum(1)


def cell(v, index) -> dict:
    v = np.asarray(v, float)
    b = month_boot(v, pd.DatetimeIndex(index))
    lo, hi = np.nanpercentile(b, [2.5, 97.5]) if np.isfinite(b).any() else (np.nan, np.nan)
    return {"n": len(v), "mean": float(v.mean()) if len(v) else np.nan, "lo": float(lo), "hi": float(hi)}


def diff_test(v, index: pd.DatetimeIndex, top: np.ndarray, bot: np.ndarray, n: int = E.BOOT, seed: int = E.SEED) -> dict:
    """Top minus bottom mean, resampling months (both groups together); normal p-value from the bootstrap sd."""
    v = np.asarray(v, float)
    c = month_codes(index)
    m = c.max() + 1
    st, kt = np.bincount(c, v * top, m), np.bincount(c, top.astype(float), m)
    sb, kb = np.bincount(c, v * bot, m), np.bincount(c, bot.astype(float), m)
    r = np.random.default_rng(seed).integers(0, m, (n, m))
    with np.errstate(invalid="ignore", divide="ignore"):
        b = st[r].sum(1) / kt[r].sum(1) - sb[r].sum(1) / kb[r].sum(1)
    d = float(v[top].mean() - v[bot].mean())
    se = float(np.nanstd(b))
    p = math.erfc(abs(d) / se / math.sqrt(2)) if se > 0 else float("nan")
    lo, hi = np.nanpercentile(b, [2.5, 97.5])
    return {"diff": d, "lo": float(lo), "hi": float(hi), "p": p}


def holm(p: dict[str, float], level: float = 0.05) -> dict[str, tuple[float, bool]]:
    """Holm-adjusted p-values and whether each test survives."""
    names = sorted(p, key=lambda k: p[k])
    out, run, m = {}, 0.0, len(names)
    for i, k in enumerate(names):
        run = max(run, min(1.0, (m - i) * p[k]))
        out[k] = (run, run < level)
    return out


def cutoffs(x: pd.Series, fit: np.ndarray) -> tuple[float, float]:
    """Tercile cutoffs from the fitting rows only."""
    q = np.nanquantile(x.to_numpy(float)[fit], [1 / 3, 2 / 3])
    return float(q[0]), float(q[1])


def tiers(x, cut: tuple[float, float]) -> np.ndarray:
    """0 bottom, 1 middle, 2 top third; -1 where missing."""
    x = np.asarray(x, float)
    return np.where(np.isnan(x), -1, np.where(x <= cut[0], 0, np.where(x > cut[1], 2, 1)))


def drawdown_from(bps: pd.Series) -> float:
    e = np.r_[1.0, np.cumprod(1 + bps.to_numpy(float) / 1e4)]
    return float((e / np.maximum.accumulate(e) - 1).min())


# ------------------------------------------------------------------------------------------------
# step A
# ------------------------------------------------------------------------------------------------
def step_a(d: pd.DataFrame, names: list[str]) -> tuple[pd.DataFrame, dict, dict]:
    fit = period(d.index, "2016-21")
    x = d[fit]
    rows, tests = [], {}
    for f in names:
        v = x[f]
        ok = v.notna().to_numpy()
        if f in E.FLAGS:
            groups = {"no": (v == 0).to_numpy(), "yes": (v == 1).to_numpy()}
            top, bot = groups["yes"], groups["no"]
        else:
            g = tiers(v, cutoffs(d[f], fit))
            groups = {"bottom": g == 0, "middle": g == 1, "top": g == 2}
            top, bot = groups["top"], groups["bottom"]
        for lab, m in groups.items():
            m = m & ok
            c = cell(x["money"][m], x.index[m])
            rows.append({"input": f, "group": lab, **c, "plain": float(x["plain"][m].mean())})
        tests[f] = diff_test(x["money"].to_numpy(), x.index, top & ok, bot & ok)
        tests[f]["plain_diff"] = float(x["plain"][top & ok].mean() - x["plain"][bot & ok].mean())
    adj = holm({k: v["p"] for k, v in tests.items()})
    for k in tests:
        tests[k]["holm"], tests[k]["survives"] = adj[k]
    week = {lab: cell(x["money"][x["weekday"] == k], x.index[x["weekday"] == k]) | {"plain": float(x["plain"][x["weekday"] == k].mean())}
            for k, lab in enumerate(("Mon", "Tue", "Wed", "Thu", "Fri"))}
    return pd.DataFrame(rows), tests, week


# ------------------------------------------------------------------------------------------------
# step B
# ------------------------------------------------------------------------------------------------
class Scaler:
    """Standardize by the fitting rows' mean and sd; missing values become the mean (0)."""

    def __init__(self, X: np.ndarray):
        self.mu = np.nanmean(X, 0)
        sd = np.nanstd(X, 0)
        self.sd = np.where(sd > 0, sd, 1.0)

    def __call__(self, X: np.ndarray) -> np.ndarray:
        return np.nan_to_num((X - self.mu) / self.sd)


def winsor(y: np.ndarray, ref: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(ref, [1, 99])
    return np.clip(y, lo, hi)


def fit_ridge(X: np.ndarray, y: np.ndarray, alpha: float):
    from sklearn.linear_model import Ridge

    s = Scaler(X)
    m = Ridge(alpha=alpha).fit(s(X), winsor(y, y))
    return s, m


def cv_ridge(X: np.ndarray, y: np.ndarray, year: np.ndarray) -> dict[float, float]:
    out = {}
    for alpha in E.ALPHAS:
        err = []
        for Y in E.CV_YEARS:
            tr, va = year < Y, year == Y
            s, m = fit_ridge(X[tr], y[tr], alpha)
            err.append(float(np.mean((m.predict(s(X[va])) - winsor(y[va], y[tr])) ** 2)))
        out[alpha] = float(np.mean(err))
    return out


def pick(cv: dict[float, float]) -> float:
    best = min(cv.values())
    return max(k for k, v in cv.items() if v <= best)


def fit_logit(X: np.ndarray, y: np.ndarray, C: float):
    from sklearn.linear_model import LogisticRegression

    s = Scaler(X)
    return s, LogisticRegression(C=C, max_iter=2000).fit(s(X), y)


def cv_logit(X: np.ndarray, y: np.ndarray, year: np.ndarray) -> dict[float, float]:
    from sklearn.metrics import log_loss

    out = {}
    for C in E.CS:
        err = []
        for Y in E.CV_YEARS:
            tr, va = year < Y, year == Y
            s, m = fit_logit(X[tr], y[tr], C)
            err.append(float(log_loss(y[va], m.predict_proba(s(X[va]))[:, 1], labels=[0, 1])))
        out[C] = float(np.mean(err))
    return out


def step_b(d: pd.DataFrame, names: list[str], tests: dict) -> dict:
    from sklearn.metrics import roc_auc_score

    fit = period(d.index, "2016-21")
    Xa = d[names].to_numpy(float)
    year = d.index.year.to_numpy()
    y = d["money"].to_numpy(float)
    cvr = cv_ridge(Xa[fit], y[fit], year[fit])
    alpha = pick(cvr)
    s, m = fit_ridge(Xa[fit], y[fit], alpha)
    scores = {"ridge": pd.Series(m.predict(s(Xa)), d.index)}
    coef = dict(zip(names, m.coef_))
    keep = [k for k in names if tests[k]["survives"]]
    if keep:
        z = Scaler(d.loc[fit, keep].to_numpy(float))(d[keep].to_numpy(float))
        scores["equal weight"] = pd.Series((z * np.sign([tests[k]["diff"] for k in keep])).mean(1), d.index)
    pl = d["plain"].to_numpy(float)
    okp = np.isfinite(pl)
    cvl = cv_logit(Xa[fit & okp], pl[fit & okp], year[fit & okp])
    C = min(cvl, key=cvl.get)
    sl, ml = fit_logit(Xa[fit & okp], pl[fit & okp], C)
    pr = ml.predict_proba(sl(Xa))[:, 1]
    auc = {p: float(roc_auc_score(pl[k], pr[k])) if len(np.unique(pl[k])) == 2 else float("nan")
           for p in PERIODS for k in [period(d.index, p) & okp]}
    return {"cv_ridge": cvr, "alpha": alpha, "coef": coef, "scores": scores, "keep": keep, "cv_logit": cvl, "C": C,
            "logit_coef": dict(zip(names, ml.coef_[0])), "auc": auc}


# ------------------------------------------------------------------------------------------------
# step C
# ------------------------------------------------------------------------------------------------
def use_daily(t: pd.DataFrame, days: pd.DatetimeIndex, tier: pd.Series, sizes: tuple[float, float, float], cost: float = E.COST) -> pd.Series:
    """Net bps a day when each trade is sized by its day's tier (missing tiers count as the middle third)."""
    k = tier.reindex(pd.DatetimeIndex(t["day"])).fillna(1).to_numpy(int)
    size = np.asarray(sizes, float)[np.where(k < 0, 1, k)]
    return daily(t, days, size, cost)


def judge(t: pd.DataFrame, days: pd.DatetimeIndex, tier: pd.Series, sizes) -> dict:
    """Everything the pass bar needs for one use of one score."""
    J = (days >= pd.Timestamp(JUDGE[0])) & (days <= pd.Timestamp(JUDGE[1]))
    out = {"cost": {}}
    for cost in (E.COST, E.COST2):
        u, e = use_daily(t, days, tier, sizes, cost), daily(t, days, cost=cost)
        out["cost"][cost] = {"use": u, "every": e}
    u, e = out["cost"][E.COST]["use"], out["cost"][E.COST]["every"]
    best = e[J].nlargest(E.BEST_DROP).index
    out["best10"] = best
    diff = (u - e)[J]
    b = month_boot(diff.to_numpy(), diff.index)
    out["diff"] = (float(diff.mean()), *(float(q) for q in np.nanpercentile(b, [2.5, 97.5])))

    def beats(uu, ee, drop=()):
        keep = ~uu.index.isin(drop)
        return {p: float(uu[keep & period(uu.index, p)].sum() - ee[keep & period(ee.index, p)].sum()) for p in PERIODS}

    out["lead"] = beats(u, e)
    out["lead2"] = beats(out["cost"][E.COST2]["use"], out["cost"][E.COST2]["every"])
    out["lead_nobest"] = beats(u, e, best)
    out["dd"] = (drawdown_from(u[J]), drawdown_from(e[J]))
    sizing = max(sizes) > 1
    checks = {"a": all(out["lead"][p] > 0 for p in LATER), "b": out["diff"][1] > 0, "c": all(out["lead2"][p] > 0 for p in LATER),
              "d": all(out["lead_nobest"][p] > 0 for p in LATER), "e": (out["dd"][0] >= E.MAX_DROP * out["dd"][1]) if sizing else True}
    out["checks"], out["pass"] = checks, all(checks.values())
    return out


def capture(money: pd.Series, tier: pd.Series) -> dict:
    """Share of each period's 20 best days flagged top third, and share of flagged trading days that lost."""
    out = {}
    for p in PERIODS:
        m = money[period(money.index, p)]
        top = m.nlargest(E.BEST_SHARE).index
        fl = tier.reindex(m.index) == 2
        traded = m != 0
        out[p] = {"best": float((tier.reindex(top) == 2).mean()), "lost": float((m[fl & traded] < 0).mean()) if (fl & traded).any() else np.nan,
                  "flagged": int(fl.sum()), "days": len(m)}
    return out


# ------------------------------------------------------------------------------------------------
# run
# ------------------------------------------------------------------------------------------------
def load_all(progress=print) -> tuple[pd.DataFrame, pd.DataFrame, dict, pd.DataFrame]:
    from .panel import load_snapshot
    from .universe_sp500 import load_history

    progress("QQQ minute bars")
    a = load_index("QQQ")
    progress("R12 trades, ten clocks")
    t = pooled(a)
    vfile = get_settings().cache_dir / INDEX_DIR / VIX_FILE
    if not vfile.exists():
        progress("downloading VIXCLS (to 2026-09-30)")
        fetch_vix(vfile)
    vix = load_vix(vfile)
    progress("breadth at 10:00 from the R10 snapshot")
    br = breadth_at_10(load_snapshot(), load_history())
    d = build(a, vix, br["breadth"].where(br["covered"]), t)
    cov = pd.Series(br["covered"].reindex(d.index).fillna(False).to_numpy(), d.index)
    cover = cov.groupby(d.index.year).mean()
    return d, t, {"coverage": cover, "vix_missing": int(d["vix"].isna().sum())}, br


def run_all(progress=print, log: bool = True) -> tuple[str, dict]:
    d, t, info, _ = load_all(progress)
    names = list(E.INPUTS)
    dropped = []
    if (info["coverage"] < E.BREADTH_MIN).any():
        names.remove("breadth")
        dropped.append("breadth")
    progress("step A")
    table, tests, week = step_a(d, names)
    progress("step B")
    B = step_b(d, names, tests)
    progress("step C")
    days = d.index
    t = t[pd.DatetimeIndex(t["day"]).isin(days)]
    fit = period(days, "2016-21")
    C = {}
    for sname, sc in B["scores"].items():
        tier = pd.Series(tiers(sc, cutoffs(sc, fit)), days)
        C[sname] = {"tier": tier, "capture": capture(d["money"], tier),
                    "uses": {u: judge(t, days, tier, E.SIZES[u]) for u in E.SIZES},
                    "spearman": {p: float(pd.Series(sc[period(days, p)]).corr(d["money"][period(days, p)], method="spearman")) for p in PERIODS}}
    res = {"d": d, "info": info, "dropped": dropped, "names": names, "table": table, "tests": tests, "week": week, "B": B, "C": C}
    rows = log_rows(res)
    res["configs"] = len({r[0] for r in rows})
    md = report(res)
    if log:
        progress(f"{write_log(rows)} rows added to {LOG_FILE.name}")
    return md, res


# ------------------------------------------------------------------------------------------------
# report and log
# ------------------------------------------------------------------------------------------------
def _f(x, s="+.1f"):
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else format(x, s)


def report(res: dict) -> str:
    d, tests, B, C = res["d"], res["tests"], res["B"], res["C"]
    md = [f"Unit sessions: {len(d):,} ({d.index[0].date()} to {d.index[-1].date()}); 2016-21 {int(period(d.index, '2016-21').sum())}, "
          f"2022-23 {int(period(d.index, '2022-23').sum())}, 2024-26 {int(period(d.index, '2024-26').sum())}. "
          f"VIX missing on {res['info']['vix_missing']} sessions.", "",
          "### Breadth coverage (share of unit sessions with at least 90% of members priced at 10:00)", "",
          "| " + " | ".join(str(y) for y in res["info"]["coverage"].index) + " |", "|" + "---|" * len(res["info"]["coverage"]),
          "| " + " | ".join(f"{v:.1%}" for v in res["info"]["coverage"]) + " |", "",
          f"Dropped inputs: {', '.join(res['dropped']) or 'none'}.", "",
          "### Step A: each input on 2016-21 (money target = net bps a day, ten clocks, 1 bp; interval from resampled months)", "",
          "| Input | Group | Days | Net bps a day [95%] | Big-move share (plain) |", "|---|---|---|---|---|"]
    for _, r in res["table"].iterrows():
        md.append(f"| {r['input']} | {r['group']} | {r['n']} | {_f(r['mean'])} [{_f(r['lo'])}, {_f(r['hi'])}] | {r['plain']:.0%} |")
    md += ["", "| Input | Top minus bottom (yes minus no), net bps [95%] | p | Holm p | Survives | Plain target, top minus bottom |", "|---|---|---|---|---|---|"]
    for k, v in sorted(tests.items(), key=lambda kv: kv[1]["p"]):
        md.append(f"| {k} | {_f(v['diff'])} [{_f(v['lo'])}, {_f(v['hi'])}] | {v['p']:.3f} | {v['holm']:.3f} | {'yes' if v['survives'] else 'no'} | {v['plain_diff']:+.0%} |")
    md += ["", "Weekday (reported, not tested):", "", "| Day | Days | Net bps a day [95%] | Big-move share |", "|---|---|---|---|"]
    md += [f"| {k} | {c['n']} | {_f(c['mean'])} [{_f(c['lo'])}, {_f(c['hi'])}] | {c['plain']:.0%} |" for k, c in res["week"].items()]
    md += ["", "### Step B: scores fitted on 2016-21", "",
           "Ridge penalty by time-series CV (validation MSE, bps squared; folds 2018, 2019, 2020, 2021):", "",
           "| alpha | " + " | ".join(f"{a:g}" for a in B["cv_ridge"]) + " |", "|---|" + "---|" * len(B["cv_ridge"]),
           "| MSE | " + " | ".join(f"{v:,.1f}" for v in B["cv_ridge"].values()) + " |", "",
           f"Chosen alpha: {B['alpha']:g}. Logistic (plain target, reported only): C = {B['C']:g}, CV log loss "
           + ", ".join(f"{c:g}: {v:.4f}" for c, v in B["cv_logit"].items()) + ".", "",
           "| Input | Ridge coefficient (bps per sd) | Logistic coefficient (per sd) |", "|---|---|---|"]
    md += [f"| {k} | {B['coef'][k]:+.2f} | {B['logit_coef'][k]:+.3f} |" for k in res["names"]]
    md += ["", "Logistic AUC for the plain target: " + ", ".join(f"{p} {v:.3f}" for p, v in B["auc"].items()) + ".", "",
           f"Holm survivors for the equal-weight score: {', '.join(B['keep']) or 'none, so only the ridge goes to Step C'}.", "",
           "Spearman correlation of each score with the money target: "
           + "; ".join(f"{s}: " + ", ".join(f"{p} {v:+.3f}" for p, v in c["spearman"].items()) for s, c in C.items()) + ".", "",
           "### Step C: frozen scores against every signal ($100,000, whole account per trade, ten clocks averaged)", "",
           "Dollars over each period at 1 bp round trip; lead = use minus every signal.", "",
           "| Score | Use | " + " | ".join(f"{p} use / every / lead" for p in PERIODS) + " | Mean daily lead 2022-26, bps [95%] | Lead at 2 bp, 2022-23 / 2024-26 | "
           "Lead without the 10 best days | Worst drop 2022-26, use / every | Pass (a b c d e) |", "|---|---|" + "---|" * (len(PERIODS) + 5)]
    for s, c in C.items():
        for u, j in c["uses"].items():
            uu, ee = j["cost"][E.COST]["use"], j["cost"][E.COST]["every"]
            per = " | ".join(f"{uu[period(uu.index, p)].sum() * 10:+,.0f} / {ee[period(ee.index, p)].sum() * 10:+,.0f} / {j['lead'][p] * 10:+,.0f}" for p in PERIODS)
            ch = " ".join("y" if v else "n" for v in j["checks"].values())
            md.append(f"| {s} | {u} | {per} | {j['diff'][0]:+.2f} [{j['diff'][1]:+.2f}, {j['diff'][2]:+.2f}] | "
                      f"{j['lead2']['2022-23'] * 10:+,.0f} / {j['lead2']['2024-26'] * 10:+,.0f} | "
                      f"{j['lead_nobest']['2022-23'] * 10:+,.0f} / {j['lead_nobest']['2024-26'] * 10:+,.0f} | "
                      f"{j['dd'][0]:.1%} / {j['dd'][1]:.1%} | {'**PASS**' if j['pass'] else 'no'} ({ch}) |")
    md += ["", "### Best days and flagged days", "", "| Score | Period | Top-third days | 20 best days flagged | Flagged trading days that lost |", "|---|---|---|---|---|"]
    for s, c in C.items():
        md += [f"| {s} | {p} | {v['flagged']} of {v['days']} | {v['best']:.0%} | {_f(v['lost'], '.0%')} |" for p, v in c["capture"].items()]
    for s, c in C.items():
        k = pd.Timestamp("2025-04-09")
        if k in c["tier"].index:
            md.append(f"\n{s}: 2025-04-09 was in the {('bottom', 'middle', 'top')[int(c['tier'][k])]} third (money target {d['money'][k]:+.1f} bps).")
    yrs = sorted(set(d.index.year))
    head = ["every signal"] + [f"{s}, {u}" for s, c in C.items() for u in c["uses"]]
    md += ["", "### By year (dollars on $100,000, 1 bp round trip)", "", "| Year | " + " | ".join(head) + " |", "|---|" + "---|" * len(head)]
    first = next(iter(C.values()))["uses"]["filter"]["cost"][E.COST]["every"]
    for y in yrs:
        vals = [first[first.index.year == y].sum() * 10] + [j["cost"][E.COST]["use"][d.index.year == y].sum() * 10 for c in C.values() for j in c["uses"].values()]
        md.append(f"| {y} | " + " | ".join(f"{v:+,.0f}" for v in vals) + " |")
    md += ["", f"Configurations tried and logged: {res['configs']}.", ""]
    return "\n".join(md)


def log_rows(res: dict) -> list[list]:
    """(name, span, setups, trades, trades/day, gross, cost, net, lo, hi, baseline, edge, edge lo, edge hi, months+, desc)."""
    d, rows, nan = res["d"], [], float("nan")
    a, b = PERIODS["2016-21"]
    span = f"{a}..{b}"
    for k, v in res["tests"].items():
        rows.append([f"r14-stepA-{k}", span, len(d[period(d.index, '2016-21')]), "", "", nan, E.COST, v["diff"], v["lo"], v["hi"], nan, nan, nan, nan, "",
                     f"R14 step A, {k}: top minus bottom third (yes minus no) of net bps a day; p {v['p']:.4f}, Holm {v['holm']:.4f}"])
    for alpha, mse in res["B"]["cv_ridge"].items():
        rows.append([f"r14-cv-ridge-{alpha:g}", span, "", "", "", nan, E.COST, mse, nan, nan, nan, nan, nan, nan, "",
                     "R14 step B, ridge CV candidate (units: validation MSE, bps squared)"])
    for C, ll in res["B"]["cv_logit"].items():
        rows.append([f"r14-cv-logit-{C:g}", span, "", "", "", nan, E.COST, ll, nan, nan, nan, nan, nan, nan, "",
                     "R14 step B, logistic CV candidate for the plain target (units: log loss), reported only"])
    for s, c in res["C"].items():
        for u, j in c["uses"].items():
            for cost, kind in ((E.COST, "main"), (E.COST2, "double")):
                uu, ee = j["cost"][cost]["use"], j["cost"][cost]["every"]
                for drop, tag in (((), ""), (j["best10"], "-nobest10")):
                    if tag and cost != E.COST:
                        continue
                    for p, (pa, pb) in PERIODS.items():
                        m = period(uu.index, p) & ~uu.index.isin(drop)
                        x, y = uu[m], ee[m]
                        cu, cd = cell(x, x.index), cell(x - y, x.index)
                        mon = (x.groupby([x.index.year, x.index.month]).sum() > 0).mean()
                        rows.append([f"r14-{s.replace(' ', '_')}-{u}-{kind}{tag}", f"{pa}..{pb}", len(x), "", "", nan, cost, cu["mean"], cu["lo"], cu["hi"],
                                     float(y.mean()), cd["mean"], cd["lo"], cd["hi"], round(float(mon), 3),
                                     f"R14 step C, {s} score, {u}, {kind} costs{' without the 10 best every-signal days of 2022-26' if tag else ''} "
                                     f"(units: net bps a day on the account, baseline = every signal; pass: {'yes' if j['pass'] else 'no'})"])
    return rows


def write_log(rows: list[list]) -> int:
    now, rev = datetime.now().isoformat(timespec="seconds"), _git_sha()

    def r4(v):
        return round(v, 4) if isinstance(v, float) else v

    with LOG_FILE.open("a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\r\n")
        for name, span, setups, trades, tpd, *rest, mon, desc in rows:
            w.writerow([now, rev, name, span, False, setups, trades, tpd, *(r4(v) for v in rest), mon, desc])
    return len(rows)

