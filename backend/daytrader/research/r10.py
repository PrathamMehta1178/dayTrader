"""R10 (issue #75) runner: step A (single-signal ICs), step B (combining), step C (baskets).

Run with `daytrader research r10-snapshot` (once) and then `daytrader research r10`.
The rules are pre-registered in research/exp_r10.py; this file only executes them.
Every IC cell and every basket config is logged to docs/experiments.csv through
experiments.log_result (IC rows: units are Spearman IC, see the description column).
"""

from __future__ import annotations

import math
import warnings
from datetime import date

import numpy as np
import pandas as pd

from . import exp_r10 as X
from .panel import (DATASET_DIR, HORIZONS, Wide, build_wide, ensure_beta, load_snapshot, rank_cs, repair_breaks,
                    session_closes, target)
from .portfolio import Book, describe, deflated_sharpe, intraday_basket, rolling_basket, slippage_matrix
from .signals import compute, earnings_events

warnings.filterwarnings("ignore", message="Mean of empty slice", category=RuntimeWarning)

PANEL_FILE = DATASET_DIR / "r10_panel.parquet"
EDGAR_EXCLUDE = {"APC", "BBT", "LB", "POM", "SATS", "SE", "STI", "TE"}  # tickers reused by other companies


# ------------------------------------------------------------------------------------------------
# data
# ------------------------------------------------------------------------------------------------
def load_earnings(w: Wide) -> tuple[pd.DataFrame, dict]:
    from ..data.edgar import _path, events_array, load_8k

    events, have = {}, 0
    for s in w.syms:
        if s in EDGAR_EXCLUDE or not _path(s).exists():
            continue
        df = load_8k(s)
        have += 1
        if len(df):
            events[s] = events_array(df, earnings_only=True)
    ev = earnings_events(w, events)
    # coverage: share of member-days whose symbol has an EDGAR file
    cols = np.array([s in events or (_path(s).exists() and s not in EDGAR_EXCLUDE) for s in w.syms])
    md = w.member.sum()
    cov = {"symbols_with_edgar": int(have), "symbols": len(w.syms), "events": int(len(ev)),
           "member_day_share": float((w.member & cols[None, :]).sum() / md)}
    return ev, cov


def period_days(w: Wide, period: str, h: str) -> np.ndarray:
    """Decision-day indices in `period` whose whole target window also lies in it."""
    a, b = (date.fromisoformat(x) for x in X.PERIODS[period])
    hd = X.HORIZON_DAYS[h]
    idx = np.flatnonzero((w.days >= a) & (w.days <= b))
    return idx[(idx + hd < w.D) & (w.days[np.minimum(idx + hd, w.D - 1)] <= b)]


def prepare(progress=print) -> dict:
    progress("loading snapshot")
    snap = load_snapshot()
    snap, breaks = repair_breaks(snap)
    progress(f"snapshot {len(snap):,} rows; split-mismatch breaks repaired: {breaks}; building matrices")
    w = build_wide(snap, session_closes())
    del snap
    ensure_beta(w)
    ev, cov = load_earnings(w)
    progress(f"{w.D} sessions x {w.N} symbols; EDGAR {cov}")
    sigs = {}
    for dec in ("0945", "1530", "close"):
        names = sorted({s for s, h in X.cells() if X.HORIZON_DECISION[h] == dec})
        sigs[dec] = compute(w, dec, names, ev)
        progress(f"signals at {dec}: {', '.join(sigs[dec])}")
    ys = {h: target(w, h) for h in X.ALL_H}
    return {"w": w, "sigs": sigs, "ys": ys, "edgar": cov, "breaks": breaks}


def coverage(w: Wide) -> pd.DataFrame:
    """Per year: members (any day), members with snapshot rows, share of member-days with a close."""
    rows = []
    years = np.array([d.year for d in w.days])
    has = np.isfinite(w.f["close"])
    for y in sorted(set(years)):
        m = years == y
        mem = w.member[m]
        any_mem = mem.any(0)
        rows.append({"year": int(y), "members_any_day": int(any_mem.sum()),
                     "with_bars": int((any_mem & has[m].any(0)).sum()),
                     "member_days_with_close": float((mem & has[m]).sum() / max(mem.sum(), 1)),
                     "avg_members_per_day": float(mem.sum(1).mean())})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------
# step A machinery
# ------------------------------------------------------------------------------------------------
def daily_ic(sig: np.ndarray, y: np.ndarray, days: np.ndarray, min_names: int = X.MIN_NAMES) -> pd.DataFrame:
    """Per decision day: Spearman IC, names, decile spread (top - bottom decile mean target)."""
    s, t = sig[days], y[days]
    ok = np.isfinite(s) & np.isfinite(t)
    rs = pd.DataFrame(np.where(ok, s, np.nan)).rank(axis=1).to_numpy()
    rt = pd.DataFrame(np.where(ok, t, np.nan)).rank(axis=1).to_numpy()
    n = ok.sum(1).astype(float)
    rs_c = rs - np.nanmean(rs, 1, keepdims=True)
    rt_c = rt - np.nanmean(rt, 1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        ic = np.nansum(rs_c * rt_c, 1) / np.sqrt(np.nansum(rs_c ** 2, 1) * np.nansum(rt_c ** 2, 1))
        pct = rs / n[:, None]
        top = np.where(ok & (pct > 0.9), t, np.nan)
        bot = np.where(ok & (pct <= 0.1), t, np.nan)
        spread = np.nanmean(top, 1) - np.nanmean(bot, 1)
    out = pd.DataFrame({"day": days, "ic": ic, "n": n, "spread": spread})
    return out[(out["n"] >= min_names) & np.isfinite(out["ic"])]


def newey_west_t(x: np.ndarray, lags: int) -> tuple[float, float]:
    """(mean, t-stat) with a Bartlett-kernel Newey-West standard error."""
    x = np.asarray(x, float)
    T = len(x)
    if T < 10:
        return float("nan"), float("nan")
    m = x.mean()
    e = x - m
    v = e @ e / T
    for lag in range(1, min(lags, T - 1) + 1):
        v += 2 * (1 - lag / (lags + 1)) * (e[lag:] @ e[:-lag]) / T
    se = math.sqrt(v / T) if v > 0 else float("nan")
    return float(m), float(m / se) if se else float("nan")


def holm(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    run = 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (m - i) * p[j]))
        adj[j] = run
    return adj


def ic_stats(sig: np.ndarray, y: np.ndarray, w: Wide, days: np.ndarray, lags: int) -> dict:
    from scipy.stats import norm

    d = daily_ic(sig, y, days)
    mean, t = newey_west_t(d["ic"].to_numpy(), lags)
    month = pd.Series(w.days[d["day"].to_numpy()]).map(lambda x: f"{x.year}-{x.month:02d}")
    bym = d["ic"].groupby(month.to_numpy()).mean()
    se = abs(mean / t) if t and np.isfinite(t) else float("nan")
    return {"ic": mean, "t": t, "p_one": float(1 - norm.cdf(t)) if np.isfinite(t) else 1.0,
            "ci_lo": mean - 1.96 * se, "ci_hi": mean + 1.96 * se, "days": int(len(d)),
            "names": float(d["n"].mean()) if len(d) else 0.0, "obs": int(d["n"].sum()),
            "months_pos": float((bym > 0).mean()) if len(bym) else float("nan"),
            "months": f"{int((bym > 0).sum())}/{len(bym)}", "spread_bps": float(d["spread"].mean() * 1e4)}


def step_a(P: dict, log: bool = True) -> pd.DataFrame:
    w, sigs, ys = P["w"], P["sigs"], P["ys"]
    rows = []
    for s, h in X.cells():
        dec = X.HORIZON_DECISION[h]
        st = ic_stats(sigs[dec][s], ys[h], w, period_days(w, "discovery", h), X.HORIZON_DAYS[h] + 5)
        rows.append({"signal": s, "horizon": h, **st})
    df = pd.DataFrame(rows)
    df["holm_p"] = holm(df["p_one"].to_numpy())
    df["survives"] = df["holm_p"] < X.HOLM_ALPHA
    if log:
        for r in df.itertuples():
            _log_ic(f"r10-A-{r.signal}-{r.horizon}", "discovery", r._asdict(),
                    f"R10 step A cell (units: Spearman IC, not R); NW t={r.t:+.2f}, Holm p={r.holm_p:.3g}, "
                    f"decile spread {r.spread_bps:+.2f} bps, survives={r.survives}")
    return df


# ------------------------------------------------------------------------------------------------
# step B
# ------------------------------------------------------------------------------------------------
def horizon_signals(h: str) -> list[str]:
    return [s for s, hh in X.cells() if hh == h]


def composite(P: dict, h: str, survivors: list[str]) -> np.ndarray | None:
    if not survivors:
        return None
    w = P["w"]
    dec = X.HORIZON_DECISION[h]
    stack = np.stack([P["sigs"][dec][s] for s in survivors])
    with np.errstate(invalid="ignore"):
        m = np.nanmean(stack, 0) if len(survivors) > 1 else stack[0]
    return rank_cs(m, w.member)


def ridge_scores(P: dict, h: str) -> tuple[np.ndarray, dict]:
    """Walk-forward ridge: one model per year (2018..2026), trained on all earlier decision days
    minus an embargo of horizon + 1 sessions. Returns the ranked OOS score and the weights."""
    w = P["w"]
    dec = X.HORIZON_DECISION[h]
    names = horizon_signals(h)
    hd = X.HORIZON_DAYS[h]
    y = P["ys"][h]
    Xs = np.stack([np.nan_to_num(P["sigs"][dec][s], nan=0.0) for s in names], -1)  # (D, N, F)
    F = len(names)
    ok = w.member & np.isfinite(y)
    yr = rank_cs(y, ok)
    XtX = np.zeros((w.D, F, F))
    Xty = np.zeros((w.D, F))
    n = np.zeros(w.D)
    for d in range(w.D):
        m = ok[d]
        if m.sum() < X.MIN_NAMES:
            continue
        A = Xs[d, m]
        XtX[d] = A.T @ A
        Xty[d] = A.T @ yr[d, m]
        n[d] = m.sum()
    score = np.full((w.D, w.N), np.nan)
    years = np.array([d.year for d in w.days])
    weights = {}
    for Y in range(X.DISCOVERY_OOS_YEARS[0], w.days[-1].year + 1):
        test = np.flatnonzero(years == Y)
        if not len(test):
            continue
        cut = test[0] - hd - 2  # last training decision day: its target ends >= 1 session before the test year
        tr = np.arange(0, cut + 1)
        A = XtX[tr].sum(0)
        b = Xty[tr].sum(0)
        nn = n[tr].sum()
        wv = np.linalg.solve(A + X.RIDGE_ALPHA_PER_ROW * nn * np.eye(F), b)
        weights[Y] = dict(zip(names, np.round(wv, 4)))
        score[test] = Xs[test] @ wv
    score[~w.member] = np.nan
    return rank_cs(score, w.member), weights


def step_b(P: dict, A: pd.DataFrame, log: bool = True) -> tuple[dict, pd.DataFrame]:
    w = P["w"]
    kept, rows = {}, []
    for h in X.ALL_H:
        surv = A[(A["horizon"] == h) & A["survives"]]["signal"].tolist()
        ca = composite(P, h, surv)
        cb, wts = ridge_scores(P, h)
        lags = X.HORIZON_DAYS[h] + 5
        cd = period_days(w, "check", h)
        sa = ic_stats(ca, P["ys"][h], w, cd, lags) if ca is not None else None
        sb = ic_stats(cb, P["ys"][h], w, cd, lags)
        da = ic_stats(ca, P["ys"][h], w, period_days(w, "discovery", h), lags) if ca is not None else None
        db_days = period_days(w, "discovery", h)
        db_days = db_days[np.array([w.days[i].year for i in db_days]) >= X.DISCOVERY_OOS_YEARS[0]]
        db = ic_stats(cb, P["ys"][h], w, db_days, lags)
        if sa is None:
            choice = "b" if sb["ic"] > 0 else "b (flagged: no survivor and check IC <= 0)"
        else:
            choice = "b" if sb["ic"] > sa["ic"] else "a"
        kept[h] = {"choice": choice[0], "score": cb if choice[0] == "b" else ca, "survivors": surv,
                   "flag": "flagged" in choice}
        rows.append({"horizon": h, "survivors": ", ".join(surv) or "none",
                     "a_disc_ic": da["ic"] if da else np.nan, "a_check_ic": sa["ic"] if sa else np.nan,
                     "a_check_t": sa["t"] if sa else np.nan, "b_disc_oos_ic": db["ic"], "b_check_ic": sb["ic"],
                     "b_check_t": sb["t"], "kept": choice, "ridge_weights_2022": wts.get(2022, {})})
        if log:
            if sa:
                _log_ic(f"r10-B-a-{h}", "check", sa, f"R10 step B (a) equal-weight composite of {surv} (units: IC)")
            _log_ic(f"r10-B-b-{h}", "check", sb, "R10 step B (b) walk-forward ridge on all ranks (units: IC); "
                    "kept-or-not is one extra look at check")
    return kept, pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------
# step C
# ------------------------------------------------------------------------------------------------
def run_basket(P: dict, h: str, score: np.ndarray, period: str, band: float | None,
               min_year: int | None = None, beta: bool = False) -> pd.DataFrame:
    w = P["w"]
    f = w.f
    a, b = (date.fromisoformat(x) for x in X.PERIODS[period])
    book = Book(k=X.K, cap=X.SECTOR_CAP, borrow_bps_year=X.BORROW_BPS_YEAR)
    inper = (w.days >= a) & (w.days <= b)
    if min_year:
        inper &= np.array([d.year >= min_year for d in w.days])
    idx = np.flatnonzero(inper)
    valid = w.member & np.isfinite(score)
    if h in ("i0945", "i1530"):
        e_col, atr_in = ("p0946", "atr_open") if h == "i0945" else ("p1531", "atr_1530")
        sl = np.s_[idx]
        return intraday_basket(score[sl], valid[sl], f[e_col][sl], f["p1555"][sl], slippage_matrix(f[atr_in][sl]),
                               slippage_matrix(f["atr_close"][sl]), w.sector, w.days[sl], book,
                               beta=f["beta"][sl] if beta else None)
    return rolling_basket(score, valid, f["close"], slippage_matrix(f["atr_close"]), w.sector, w.days, band, book,
                          first=int(idx[0]), last=int(idx[-1]), beta=f["beta"] if beta else None)


HEDGE_BPS_SIDE = 1.0  # SPY: sub-cent spread on a ~$400+ ETF; 1 bp per side is conservative


def hedged(P: dict, h: str, df: pd.DataFrame) -> pd.DataFrame:
    """POST-HOC DIAGNOSTIC (not pre-registered, cannot pass): the same basket with its net beta
    hedged in SPY over the same window (gross - bb x r_SPY), paying HEDGE_BPS_SIDE on the hedge
    notional traded (intraday: open and close |bb| every day; rolling: |change in bb|)."""
    w = P["w"]
    di = {d: k for k, d in enumerate(w.days)}
    idx = np.array([di[d] for d in df["day"]])
    s = w.spy
    with np.errstate(invalid="ignore", divide="ignore"):
        if h == "i0945":
            rm = s["p1555"][idx] / s["p0946"][idx] - 1
        elif h == "i1530":
            rm = s["p1555"][idx] / s["p1531"][idx] - 1
        else:
            nxt = np.minimum(idx + 1, w.D - 1)
            rm = np.where(idx + 1 < w.D, s["close"][nxt] / s["close"][idx] - 1, 0.0)
    bb = df["bb"].fillna(0.0).to_numpy()
    if not h.startswith("i"):
        bb = np.where(df["n_long"].to_numpy() + df["n_short"].to_numpy() > 0, bb, 0.0)
    traded = 2 * np.abs(bb) if h.startswith("i") else np.abs(np.diff(np.r_[0.0, bb]))
    out = df.copy()
    out["gross"] = df["gross"] - bb * np.nan_to_num(rm)
    out["cost"] = df["cost"] + traded * HEDGE_BPS_SIDE / 1e4
    out["net"] = out["gross"] - out["cost"] - out["borrow"]
    out["net2x"] = out["gross"] - 2 * (out["cost"] + out["borrow"])
    return out


def step_c(P: dict, kept: dict, log: bool = True) -> tuple[pd.DataFrame, dict]:
    disc, finals = [], {}
    for h in X.ALL_H:
        k = kept[h]
        min_year = X.DISCOVERY_OOS_YEARS[0] if k["choice"] == "b" else None
        bands = [None] if h.startswith("i") else list(X.BANDS)
        best = None
        for band in bands:
            df = run_basket(P, h, k["score"], "discovery", band, min_year)
            st = describe(df)
            name = f"r10-C-{h}-{k['choice']}" + (f"-band{int(band * 100)}" if band else "")
            disc.append({"config": name, "horizon": h, "band": band, "period": "discovery", **st})
            if log:
                _log_basket(name, "discovery", st, f"R10 step C basket, discovery (band pick); score ({k['choice']})")
            if best is None or st["sharpe"] > best[1]["sharpe"]:
                best = (band, st)
        finals[h] = {"band": best[0], "name": f"r10-C-{h}-{k['choice']}" + (f"-band{int(best[0] * 100)}" if best[0] else "")}
    disc_df = pd.DataFrame(disc)
    sr_var = float(np.nanvar(disc_df["sr_daily"].to_numpy(), ddof=1))
    rows = []
    for h in X.ALL_H:
        k, fin = kept[h], finals[h]
        res = {"discovery": next(r for r in disc if r["config"] == fin["name"])}
        for period in ("check", "confirm"):
            df = run_basket(P, h, k["score"], period, fin["band"])
            res[period] = describe(df)
            if log:
                _log_basket(fin["name"], period, res[period], f"R10 step C frozen final basket ({period})")
        c = res["confirm"]
        dsr = deflated_sharpe(c["sr_daily"], c["days"], c["skew"], c["kurt"], sr_var, X.N_BASKET_CONFIGS)
        ok, why = X.passes(res["check"], c, dsr)
        fin.update({"dsr": dsr, "pass": ok, "why": why, "res": res})
        for period in ("discovery", "check", "confirm"):
            rows.append({"basket": fin["name"], "horizon": h, "period": period, **res[period],
                         "dsr": dsr if period == "confirm" else np.nan})
    return pd.DataFrame(rows), {"finals": finals, "disc": disc_df, "sr_var": sr_var}


def hedged_diagnostic(P: dict, kept: dict, finals: dict, log: bool = True) -> pd.DataFrame:
    """POST-HOC (written after seeing step C): the frozen final baskets with their net beta hedged
    in SPY. Decides nothing; it only shows how much of each basket's P&L is market exposure."""
    rows = []
    for h in X.ALL_H:
        k, fin = kept[h], finals[h]
        for period in ("discovery", "check", "confirm"):
            min_year = X.DISCOVERY_OOS_YEARS[0] if (period == "discovery" and k["choice"] == "b") else None
            raw = run_basket(P, h, k["score"], period, fin["band"], min_year, beta=True)
            st = describe(hedged(P, h, raw))
            rows.append({"basket": fin["name"] + "+spy-hedge", "period": period, "net_beta": float(raw["bb"].mean()), **st})
            if log:
                _log_basket(fin["name"] + "-spyhedge", period, st,
                            "R10 POST-HOC diagnostic, not pre-registered: final basket with its beta hedged in SPY")
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------
# logging (experiments.csv through experiments.log_result)
# ------------------------------------------------------------------------------------------------
def _period_str(period: str) -> tuple[str, str]:
    return X.PERIODS[period]


def _log_ic(name: str, period: str, st: dict, desc: str) -> None:
    from .experiments import Experiment, log_result

    s = {"period": _period_str(period), "setups": int(st["obs"]), "trades_per_day": st["names"],
         "gross_r": st["ic"], "cost_r": 0.0,
         "net": {"n": int(st["days"]), "avg": st["ic"], "ci_lo": st["ci_lo"], "ci_hi": st["ci_hi"]},
         "months_positive": st["months"]}
    log_result(Experiment(name, desc), s, include_holdout=False)


def _log_basket(name: str, period: str, st: dict, desc: str) -> None:
    from .experiments import Experiment, log_result

    if not st.get("days"):
        return
    s = {"period": _period_str(period), "setups": int(st["days"] * 2 * X.K), "trades_per_day": 2 * X.K * st["turnover"],
         "gross_r": st["gross_bps"], "cost_r": st["cost_bps"],
         "net": {"n": st["days"], "avg": st["net_bps"], "ci_lo": float("nan"), "ci_hi": float("nan")},
         "months_positive": st["months"]}
    d = (f"{desc} (units: bps of capital a day, not R); Sharpe {st['sharpe']:+.2f} "
         f"[{st['sharpe_lo']:+.2f}, {st['sharpe_hi']:+.2f}], 2x costs {st['net2x_bps']:+.2f} bps, "
         f"turnover {st['turnover']:.0%}, maxDD {st['max_dd_pct']:.1f}%")
    log_result(Experiment(name, d), s, include_holdout=False)


# ------------------------------------------------------------------------------------------------
# report
# ------------------------------------------------------------------------------------------------
def md_table(df: pd.DataFrame, floatfmt: str = ".3f") -> str:
    """Markdown table without the optional tabulate dependency."""
    def cell(v):
        if isinstance(v, (float, np.floating)):
            return "n/a" if not np.isfinite(v) else format(float(v), floatfmt)
        return str(v)

    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "---|" * len(df.columns)
    body = ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([head, sep, *body])


def _f(x, fmt="{:+.4f}"):
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else fmt.format(x)


def report(P: dict, A: pd.DataFrame, Bt: pd.DataFrame, Ct: pd.DataFrame, extra: dict, diag: pd.DataFrame | None,
           hedge: pd.DataFrame | None = None) -> str:
    L = ["## R10 results", ""]
    L += ["### Data coverage", "", md_table(coverage(P["w"])), "",
          f"EDGAR: {P['edgar']}", "", f"Split-adjustment breaks repaired: {P.get('breaks')}", ""]
    L += ["### Step A: single-signal ICs (discovery 2016-01-04..2021-12-31, 43 cells, Holm)", "",
          "| signal | horizon | mean IC | NW t | Holm p | months IC > 0 | decile spread bps | names/day | survives |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in A.itertuples():
        L.append(f"| {r.signal} | {r.horizon} | {r.ic:+.4f} | {r.t:+.2f} | {r.holm_p:.3g} | {r.months} | "
                 f"{r.spread_bps:+.2f} | {r.names:.0f} | {'**yes**' if r.survives else 'no'} |")
    L += ["", "### Step B: combining (OOS IC on check 2022-23)", "",
          "| horizon | survivors | (a) discovery IC (in-sample) | (a) check IC [t] | (b) discovery OOS IC 2018-21 | (b) check IC [t] | kept |",
          "|---|---|---|---|---|---|---|"]
    for r in Bt.itertuples():
        L.append(f"| {r.horizon} | {r.survivors} | {_f(r.a_disc_ic)} | {_f(r.a_check_ic)} [{_f(r.a_check_t, '{:+.2f}')}] | "
                 f"{_f(r.b_disc_oos_ic)} | {_f(r.b_check_ic)} [{_f(r.b_check_t, '{:+.2f}')}] | {r.kept} |")
    L += ["", "Choosing (a) vs (b) on check is one extra test (pre-registered).", "",
          f"### Step C: baskets (10 long / 10 short, dollar-neutral; {X.N_BASKET_CONFIGS} configs tried; "
          f"variance of discovery daily Sharpes {extra['sr_var']:.2e})", "",
          "Discovery configs (band pick):", "",
          "| config | days | gross bps/day | cost | net | Sharpe [95% CI] | turnover | months + |",
          "|---|---|---|---|---|---|---|---|"]
    for r in extra["disc"].itertuples():
        L.append(f"| {r.config} | {r.days} | {r.gross_bps:+.2f} | {r.cost_bps:.2f} | {r.net_bps:+.2f} | "
                 f"{r.sharpe:+.2f} [{r.sharpe_lo:+.2f}, {r.sharpe_hi:+.2f}] | {r.turnover:.0%} | {r.months} |")
    L += ["", "Frozen final baskets:", "",
          "| basket | period | days | gross | cost | net bps/day | Sharpe [95% CI] | max DD % | turnover | months + | net at 2x costs | deflated Sharpe | per year (net bps/day) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in Ct.itertuples():
        yrs = ", ".join(f"{k}: {v:+.1f}" for k, v in r.by_year.items())
        L.append(f"| {r.basket} | {r.period} | {r.days} | {r.gross_bps:+.2f} | {r.cost_bps:.2f} | {r.net_bps:+.2f} | "
                 f"{r.sharpe:+.2f} [{r.sharpe_lo:+.2f}, {r.sharpe_hi:+.2f}] | {r.max_dd_pct:.1f} | {r.turnover:.0%} | "
                 f"{r.months} ({r.months_pos:.0%}) | {r.net2x_bps:+.2f} | {_f(r.dsr, '{:.3f}')} | {yrs} |")
    L += ["", "Pass bar:", ""]
    for h, fin in extra["finals"].items():
        L.append(f"- {fin['name']}: {'**PASS**' if fin['pass'] else 'fail'}" + ("" if fin["pass"] else f" ({'; '.join(fin['why'])})"))
    if hedge is not None:
        L += ["", "### Post-hoc diagnostic (not pre-registered, cannot pass): final baskets with their beta hedged in SPY", "",
              "| basket | period | mean net beta | gross | cost | net bps/day | Sharpe [95% CI] | months + | net at 2x costs | per year |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for r in hedge.itertuples():
            yrs = ", ".join(f"{k}: {v:+.1f}" for k, v in r.by_year.items())
            L.append(f"| {r.basket} | {r.period} | {r.net_beta:+.2f} | {r.gross_bps:+.2f} | {r.cost_bps:.2f} | {r.net_bps:+.2f} | "
                     f"{r.sharpe:+.2f} [{r.sharpe_lo:+.2f}, {r.sharpe_hi:+.2f}] | {r.months} | {r.net2x_bps:+.2f} | {yrs} |")
    if diag is not None:
        L += ["", "### Diagnostic (decided nothing; computed after step C): survivors' IC by period", "",
              md_table(diag, "+.4f")]
    return "\n".join(L)


def diagnostics(P: dict, A: pd.DataFrame) -> pd.DataFrame:
    w = P["w"]
    rows = []
    for r in A[A["survives"]].itertuples():
        dec = X.HORIZON_DECISION[r.horizon]
        row = {"signal": r.signal, "horizon": r.horizon, "discovery": r.ic}
        for period in ("check", "confirm"):
            st = ic_stats(P["sigs"][dec][r.signal], P["ys"][r.horizon], w, period_days(w, period, r.horizon),
                          X.HORIZON_DAYS[r.horizon] + 5)
            row[period] = st["ic"]
            row[f"{period}_t"] = st["t"]
        rows.append(row)
    return pd.DataFrame(rows)


def save_panel(P: dict) -> None:
    from .panel import long_panel

    lp = long_panel(P["w"], P["sigs"], P["ys"])
    lp.to_parquet(PANEL_FILE)


def run_all(progress=print, log: bool = True, save: bool = True) -> str:
    P = prepare(progress)
    if save:
        save_panel(P)
        progress(f"panel saved to {PANEL_FILE}")
    A = step_a(P, log)
    progress(f"step A: {int(A['survives'].sum())} survivors")
    kept, Bt = step_b(P, A, log)
    progress("step B done: " + ", ".join(f"{h}={k['choice']}" for h, k in kept.items()))
    Ct, extra = step_c(P, kept, log)
    progress("step C done")
    diag = diagnostics(P, A)
    hedge = hedged_diagnostic(P, kept, extra["finals"], log)
    progress("post-hoc hedge diagnostic done")
    return report(P, A, Bt, Ct, extra, diag, hedge)
