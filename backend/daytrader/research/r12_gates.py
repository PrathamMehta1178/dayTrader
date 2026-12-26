"""R12 gates: a hypothetical run of the QQQ noise-area strategy through the app's gates 2-4, approving whatever passes.

Written before any result was seen. The question: do the model, risk and daily-budget gates do better than taking
every signal, when nobody looks at the trades?

Run. Gate 1 (strategy enabled) is assumed on, in this simulation only. For each signal, in time order:
  - app rule: one signal per side per session (`Engine._first_signal`), counted before the gates, as in the engine
  - gate 2, model: score >= threshold, both learned from earlier years only
  - gate 3, risk: the real `risk.evaluate` with the app's default limits on a compounding $100,000 account
  - gate 4, budget: fewer than 3 proposals so far this session
Whatever passes is taken at once and filled at the next minute's open. The strategy's own exits are used. It has no
stop, so the risk gate sizes on a planned stop one typical day's move (14-day mean |open to close|) from the entry;
that stop only sets the size and is not simulated as an order.

Model. Each year is scored by models trained only on trades from before it (5-day gap). The threshold is the app's own
rule (`netr.pick_threshold`), fitted on out-of-sample scores from earlier years. 2016 trains, 2017 gives the first
out-of-sample scores, so gating starts in 2018. Four candidates: the app's recipe on QQQ alone, the same on ten funds,
a regression on ten funds, and a linear model on ten funds. The one with the best daily Sharpe for QQQ in 2018-21 is
kept. 2022-01 to 2026-09 is then read once and is unseen for the MODEL. It is not unseen for the strategy, which was
picked as the best of three funds with those years in view. Nothing dated on or after the holdout is loaded.

Judged on 2022-26: mean net bps of approved minus all signals, day-clustered 95% interval. Averages are over ten clock
offsets, so no lucky minute decides. Expected result: no reliable gain, because wins are few, large and hard to foresee.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from ..ml import netr
from ..risk import AccountState, RiskConfig, evaluate
from ..strategies.base import Setup
from .r12 import INDEX_COST, INDEXES, M, PERIODS, UNSEEN, boot, load_index, load_unseen, pooled, sharpe
from .panel import check_no_holdout

FUND = "QQQ"
START_CASH = 100_000.0
BUDGET = 3  # Settings.engine_daily_budget default
RISK = RiskConfig(count_pending_toward_max_positions=True)  # the app's defaults, not this machine's .env
FIRST_OOS, FIRST_GATED = 2017, 2018
CHOICE, UNSEEN_YEARS = (2018, 2021), (2022, 2026)
FEATURES = ["minute", "side", "move", "from_open", "gap", "over_band", "over_vwap", "band", "vol14", "vol_ratio", "r1", "r5", "r20",
            "rvol", "last30", "range", "straight", "spy_move", "spy_over_band", "weekday"]
_ALL = [*INDEXES, *UNSEEN]
CANDIDATES = {  # name -> (target, funds to train on)
    "app recipe, QQQ only": ("net_cls_iso", [FUND]),
    "app recipe, ten funds": ("net_cls_iso", _ALL),
    "size regression, ten funds": ("net_reg", _ALL),
    "linear, ten funds": ("linear", _ALL),
}


# ------------------------------------------------------------------------------------------------
# features: only minutes before the decision and earlier sessions
# ------------------------------------------------------------------------------------------------
def frame(a: dict) -> dict:
    """Per-minute quantities known at the close of each minute."""
    cl = pd.DataFrame(a["close"]).ffill(axis=1).to_numpy()
    op = pd.DataFrame(a["open"]).bfill(axis=1).ffill(axis=1).to_numpy()
    hi = np.fmax.accumulate(a["high"], 1)
    lo = np.fmin.accumulate(a["low"], 1)
    vol = np.nan_to_num(a["volume"])
    cv = np.cumsum(vol, 1)
    o0, pc = op[:, 0], np.r_[np.nan, cl[:-1, -1]]
    oc = pd.Series(np.abs(cl[:, -1] / o0 - 1))
    day = pd.Series(cl[:, -1])

    def prior(x, n):
        return pd.DataFrame(x).rolling(n, min_periods=n).mean().shift(1).to_numpy()

    sig = prior(np.abs(cl / o0[:, None] - 1), 14)
    path = np.cumsum(np.abs(np.diff(cl, axis=1, prepend=o0[:, None])), 1)
    return {"cl": cl, "o0": o0, "pc": pc, "hi": hi, "lo": lo, "sig": sig, "cv": cv, "cv14": prior(cv, 14), "path": path,
            "vwap": np.cumsum(np.nan_to_num((a["high"] + a["low"] + a["close"]) / 3) * vol, 1) / np.maximum(cv, 1),
            "up": np.maximum(o0, pc)[:, None] * (1 + sig), "dn": np.minimum(o0, pc)[:, None] * (1 - sig),
            "vol14": prior(oc, 14)[:, 0], "vol60": prior(oc, 60)[:, 0],
            **{f"r{n}": (day.shift(1) / day.shift(1 + n) - 1).to_numpy() for n in (1, 5, 20)}}


def signals(sym: str, a: dict, spy: dict) -> pd.DataFrame:
    """Every signal at every clock offset with its features (`x_*`), the decision price and its net result."""
    t = pooled(a)
    f, g = frame(a), frame(spy)
    days = pd.DatetimeIndex(a["days"])
    d, k, s = days.get_indexer(pd.DatetimeIndex(t["day"])), t["em"].to_numpy() - 1, t["side"].to_numpy()
    e = pd.DatetimeIndex(spy["days"]).get_indexer(pd.DatetimeIndex(t["day"]))
    p, v = f["cl"][d, k], f["vol14"][d]

    def over(q, r, c, px):
        edge = np.where(s > 0, q["up"][r, c], q["dn"][r, c])
        return s * (px / edge - 1)

    def spy_only(x):
        return np.where(e >= 0, x, np.nan)

    x = {"minute": k + 1, "side": s, "move": s * (p / f["pc"][d] - 1) / v, "from_open": s * (p / f["o0"][d] - 1) / v,
         "gap": s * (f["o0"][d] / f["pc"][d] - 1) / v, "over_band": over(f, d, k, p) / v, "over_vwap": s * (p / f["vwap"][d, k] - 1) / v,
         "band": f["sig"][d, k] / v, "vol14": v, "vol_ratio": v / f["vol60"][d],
         **{n: s * f[n][d] / v for n in ("r1", "r5", "r20")}, "rvol": f["cv"][d, k] / f["cv14"][d, k],
         "last30": s * (p / f["cl"][d, np.maximum(k - 29, 0)] - 1) / v, "range": (f["hi"][d, k] / f["lo"][d, k] - 1) / v,
         "straight": np.abs(p - f["o0"][d]) / np.maximum(f["path"][d, k], 1e-9),
         "spy_move": spy_only(s * (g["cl"][e, k] / g["pc"][e] - 1) / v), "spy_over_band": spy_only(over(g, e, k, g["cl"][e, k]) / v),
         "weekday": days[d].day_of_week}
    t = t.assign(symbol=sym, strategy="noise", price=p, typical=v, net=t["g"] - INDEX_COST, **{f"x_{n}": x[n] for n in FEATURES})
    t["net_r"] = t["net"] / 1e4 / t["typical"]  # in typical days' moves, so funds and years are comparable
    return t[np.isfinite(t["typical"])].reset_index(drop=True)


# ------------------------------------------------------------------------------------------------
# gate 2: walk-forward scores and thresholds
# ------------------------------------------------------------------------------------------------
def _raw(target: str, tr: pd.DataFrame, te: pd.DataFrame) -> np.ndarray:
    if target == "linear":
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        m = make_pipeline(SimpleImputer(), StandardScaler(), Ridge(alpha=len(tr) / 10))
        return m.fit(netr.matrix(tr, FEATURES), tr["net_r"].clip(-3, 3)).predict(netr.matrix(te, FEATURES))
    # the ten clocks repeat nearly the same trade, so leaves need more rows than in the app
    v = netr.Variant("r12-gates", target=target, features=FEATURES, params=dict(netr.NET_PARAMS, min_child_samples=max(100, len(tr) // 50)))
    return netr.fit_predict(v, tr, te)[0]


def model_gate(d: pd.DataFrame, target: str, funds: list[str], last: int = UNSEEN_YEARS[1]) -> pd.DataFrame:
    """QQQ signals from FIRST_GATED on with `score`, `threshold` and `ok`. Year Y uses nothing from Y or later."""
    d = d[d["symbol"].isin(funds)].reset_index(drop=True)
    q = d[d["symbol"] == FUND].copy()
    yr, q["raw"] = q["day"].dt.year, np.nan
    for y in range(FIRST_OOS, last + 1):
        if (yr == y).any():
            q.loc[yr == y, "raw"] = _raw(target, d[d["day"] < pd.Timestamp(y, 1, 1) - pd.Timedelta(days=5)], q[yr == y])
    out = []
    for y in range(FIRST_GATED, last + 1):
        now = q[yr == y].copy()
        past = q[(yr < y) & q["raw"].notna() & (q["day"] < pd.Timestamp(y, 1, 1) - pd.Timedelta(days=5))]
        if now.empty:
            continue
        r = past["net_r"].to_numpy()
        iso = netr.fit_isotonic(past["raw"].to_numpy(), r) if target == "net_cls_iso" else None
        scale = (lambda z: iso.predict(z)) if iso is not None else (lambda z: z)  # noqa: B023 (used within this loop step)
        thr, _, _ = netr.pick_threshold(scale(past["raw"].to_numpy()), r, max(100, int(0.1 * len(past))))
        now["score"], now["threshold"] = scale(now["raw"].to_numpy()), thr
        out.append(now)
    q = pd.concat(out, ignore_index=True)
    return q.assign(ok=q["score"] >= q["threshold"])


# ------------------------------------------------------------------------------------------------
# gates 3 and 4: one simulated account
# ------------------------------------------------------------------------------------------------
def simulate(t: pd.DataFrame, use_model: bool = True, once: bool = True, risk: RiskConfig = RISK, cost: float = INDEX_COST) -> pd.DataFrame:
    """Walk one clock's signals through the gates in time order. Adds `status`, `shares`, `pnl`, `equity`."""
    equity, rows = START_CASH, []
    for day, g in t.sort_values(["day", "em"]).groupby("day", sort=True):
        opened, today, taken, seen = equity, 0.0, 0, set()
        for r in g.itertuples():
            status, shares, pnl = "taken", 0, 0.0
            ts = pd.Timestamp(day).tz_localize("America/New_York") + pd.Timedelta(minutes=570 + int(r.em))
            stop = r.price * (1 - r.side * r.typical)
            acct = AccountState(equity=equity, buying_power=2 * equity, realized_pnl_today=today, last_equity=opened)
            if once and r.side in seen:
                status = "repeat"
            elif use_model and not r.ok:
                status = "model"
            else:
                dec = evaluate(Setup(FUND, "noise", "long" if r.side > 0 else "short", ts, r.price, stop, r.price), acct, ts, M - r.em, risk)
                shares = dec.shares
                status = "risk" if not dec.approved else "budget" if taken >= BUDGET else "taken"
            seen.add(r.side)
            if status == "taken":
                pnl = shares * r.ep * (r.g - cost) / 1e4
                taken += 1
                today += pnl
                equity += pnl
            else:
                shares = 0
            rows.append((r.Index, status, shares, pnl, equity))
    s = pd.DataFrame(rows, columns=["i", "status", "shares", "pnl", "equity"]).set_index("i")
    return t.join(s)


def accounts(t: pd.DataFrame, days: pd.DatetimeIndex, **kw) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One account per clock offset. Returns the signals with their status, and end-of-day equity (day x clock)."""
    sims = [simulate(g, **kw) for _, g in t.groupby("offset")]
    eq = pd.concat([s.groupby("day")["pnl"].sum().reindex(days).fillna(0).cumsum().add(START_CASH).rename(int(s["offset"].iloc[0])) for s in sims], axis=1)
    return pd.concat(sims), eq


def years(t: pd.DataFrame, a: int, b: int) -> pd.DataFrame:
    return t[t["day"].dt.year.between(a, b)]


def summary(s: pd.DataFrame, eq: pd.DataFrame) -> dict:
    k = s[s["status"] == "taken"]
    m = eq.mean(axis=1)
    lo, hi = boot(k["net"], k["day"]) if len(k) else (np.nan, np.nan)
    start = np.full((1, eq.shape[1]), START_CASH)
    peak = np.maximum.accumulate(np.r_[start, eq.to_numpy()], 0)
    return {"trades": len(k) / eq.shape[1], "win": float((k["net"] > 0).mean()), "bps": float(k["net"].mean()), "lo": lo, "hi": hi,
            "profit": float(m.iloc[-1] - START_CASH), "worst_clock": float(eq.iloc[-1].min() - START_CASH), "best_clock": float(eq.iloc[-1].max() - START_CASH),
            "sharpe": sharpe(m.diff().fillna(m.iloc[0] - START_CASH)), "drawdown": float((np.r_[start, eq.to_numpy()] / peak - 1).min()),
            "position": float((k["shares"] * k["ep"]).mean() / START_CASH) if len(k) else 0.0}


# ------------------------------------------------------------------------------------------------
def run(progress=print, workers: int = 4) -> tuple[list[dict], str, dict]:
    with ProcessPoolExecutor(workers) as pool:
        return _run(progress, pool)


def _run(progress, pool) -> tuple[list[dict], str, dict]:
    spy = load_index("SPY")
    parts, qdays = [], None
    for s in _ALL:
        progress(f"signals {s}")
        a = spy if s == "SPY" else load_index(s) if s in INDEXES else load_unseen(s)
        if s == FUND:
            qdays = pd.DatetimeIndex(a["days"])
        parts.append(signals(s, a, spy))
    d = pd.concat(parts, ignore_index=True)
    d["day"] = pd.to_datetime(d["day"])
    check_no_holdout(d["day"].dt.date.unique())

    def dset(a, b):
        return qdays[(qdays.year >= a) & (qdays.year <= b)]

    progress("four models, side by side")
    jobs = {name: pool.submit(model_gate, d, target, funds) for name, (target, funds) in CANDIDATES.items()}
    gated, choice = {}, {}
    md = ["### Choosing the model on 2018-21 (QQQ, ten clocks)", "", "| Model | Approved | Net bps, approved | Net bps, all | Daily Sharpe, approved |", "|---|---|---|---|---|"]
    for name, job in jobs.items():
        gated[name] = q = job.result()
        c = years(q, *CHOICE)
        x = (c["net"] * c["ok"]).groupby(c["day"]).sum().reindex(dset(*CHOICE)).fillna(0)
        choice[name] = sharpe(x)
        md.append(f"| {name} | {c['ok'].mean():.0%} | {c['net'][c['ok']].mean():+.1f} | {c['net'].mean():+.1f} | {choice[name]:+.2f} |")
    best = max(choice, key=choice.get)
    md += ["", f"Kept: **{best}**.", ""]
    log, res = [], {"best": best, "gated": gated, "days": qdays}
    md += ["### Do the approved trades beat all trades? (net bps per trade, 1 bp round trip)", "",
           "| Model | Years | All | Approved | Rejected | Approved minus all |", "|---|---|---|---|---|---|"]
    for name, q in gated.items():
        cells = {}
        for lab, (a, b) in (("2018-21", CHOICE), ("2022-26", UNSEEN_YEARS)):
            c = years(q, a, b)
            net, ok = c["net"].to_numpy(), c["ok"].to_numpy()
            df = netr.diff_ci(net, ok, c["day"].to_numpy())
            md.append(f"| {'**' + name + '**' if name == best else name} | {lab} | {net.mean():+.1f} | {net[ok].mean() if ok.any() else float('nan'):+.1f} ({ok.mean():.0%}) | "
                      f"{net[~ok].mean() if (~ok).any() else float('nan'):+.1f} | {df[0]:+.1f} [{df[1]:+.1f}, {df[2]:+.1f}] |")
            cells[lab] = (c, df)
        log.append({"name": f"r12-gates-{name.replace(', ', '-').replace(' ', '_')}", "cells": cells})
    q = gated[best]
    for lab, (a, b) in (("2022-26, unseen by the model", UNSEEN_YEARS), ("2018-21, used to choose the model", CHOICE)):
        progress(f"accounts {lab}")
        t, days = years(q, a, b), dset(a, b)
        md += ["", f"### $100,000 account, {lab}", "",
               "| Run | Trades | Win | Net bps | Profit (worst to best clock) | Sharpe | Worst drop |", "|---|---|---|---|---|---|---|"]
        runs = (("every signal, risk and budget gates only", dict(use_model=False, once=False)),
                ("+ one signal per side per day", dict(use_model=False)),
                ("+ model gate = **all gates**", {}),
                ("all gates, 4 bps round trip (the app's cost floor)", dict(cost=4.0)))
        done = [pool.submit(accounts, t, days, **kw) for _, kw in runs]
        for (run_name, kw), job in zip(runs, done):
            s, eq = job.result()
            m = summary(s, eq)
            shift = 0 if "cost" not in kw else kw["cost"] - INDEX_COST
            md.append(f"| {run_name} | {m['trades']:.0f} | {m['win']:.0%} | {m['bps'] - shift:+.1f} [{m['lo'] - shift:+.1f}, {m['hi'] - shift:+.1f}] | "
                      f"{m['profit']:+,.0f} ({m['worst_clock']:+,.0f} to {m['best_clock']:+,.0f}) | {m['sharpe']:+.2f} | {m['drawdown']:.1%} |")
            res[(lab[:7], run_name)] = (s, eq, m)
        s, eq, m = res[(lab[:7], "+ model gate = **all gates**")]
        n = s["status"].value_counts() / len(eq.columns)
        md += ["", "Signals per clock: " + ", ".join(f"{k} {v:.0f}" for k, v in n.items()) + f". Average position {m['position']:.0%} of the starting account.", "",
               "| Year | All gates | Without the model gate |", "|---|---|---|"]
        s0 = res[(lab[:7], "+ one signal per side per day")][0]
        by = [x.groupby(x["day"].dt.year)["pnl"].sum() / len(eq.columns) for x in (s, s0)]
        md += [f"| {y} | {by[0].get(y, 0):+,.0f} | {by[1].get(y, 0):+,.0f} |" for y in by[1].index]
    return log, "\n".join(md), res


def rows_for_log(log: list[dict]) -> list[dict]:
    """In `r12.write_log`'s shape. Its period columns are the round's, so 2022-26 is split and 2016-21 starts in 2018."""
    out = []
    for r in log:
        q = pd.concat([c for c, _ in r["cells"].values()])
        q = q[q["ok"]]
        k = {p: q[(q["day"] >= pd.Timestamp(a)) & (q["day"] <= pd.Timestamp(b))] for p, (a, b) in PERIODS.items()}
        ci = {p: boot(x["net"], x["day"]) for p, x in k.items()}
        out.append({"name": r["name"], "cells": {p: {"n": len(x), "mean": float(x["net"].mean()), "lo": ci[p][0], "hi": ci[p][1]} for p, x in k.items()},
                    "days": {p: x["day"].nunique() for p, x in k.items()}, "gross": {p: float(x["g"].mean()) for p, x in k.items()}, "cost": INDEX_COST,
                    "desc": "QQQ noise area, ten clocks, walk-forward model gate (gating starts 2018)"})
    return out
