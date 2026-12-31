"""R12: index intraday momentum, a strength score, and bigger bets on the strongest trades.

This round is EXPLORATORY. The user asked for a free search for "the best filter" plus a strength score that
justifies more risk on rare trades, without pre-registration. What protects it from luck instead: every choice
(cutoffs, winners) is made on 2016-21 only and then read on 2022-23 and 2024-01..2026-09, the number of
configurations is reported, and nothing dated on or after the holdout is loaded.

Index part. The published "noise area" rules (Zarattini, Aziz & Barbon 2024), unchanged except for unlevered
sizing: at each check the close must be beyond max(open, prior close) * (1 + sigma) and beyond VWAP to be long
(mirror for short), where sigma is the 14-session mean absolute move from the open at that minute. Otherwise
flat. Orders fill at the next minute's open and everything is closed at 16:00.

Stock part. Point-in-time S&P 500 members at 09:45 (decide) / 09:46 (enter) / 15:55 (exit), R10's snapshot:
(1) every pair of simple filters, long and short; (2) a walk-forward LightGBM whose predicted size is the
strength score. Returns are hedged with beta x SPY and pay the shared cost model on the stock leg.

Units are bps of the position, not R.
"""

from __future__ import annotations

import csv
import itertools
from datetime import date, datetime

import numpy as np
import pandas as pd

from ..config import get_settings
from .experiments import LOG_FILE, _git_sha
from .panel import (KNOWN_BREAKS, build_wide, check_no_holdout, ensure_beta, load_snapshot, loo_sector_mean, repair_breaks,
                    session_closes)

PERIODS = {
    "2016-21": (date(2016, 1, 4), date(2021, 12, 31)),
    "2022-23": (date(2022, 1, 3), date(2023, 12, 29)),
    "2024-26": (date(2024, 1, 2), date(2026, 9, 30)),
}
INDEXES = ("QQQ", "SPY", "IWM")
UNSEEN = ("XLK", "SMH", "DIA", "XLF", "XLE", "GLD", "TLT")  # funds never looked at before the rules were fixed
INDEX_COST = 1.0  # bps per round trip: a 1-cent spread on these funds plus a margin
CUTOFFS = (0.0, 0.0025, 0.005, 0.0075, 0.01, 0.0125, 0.015, 0.02)
OFFSETS = range(0, 30, 3)
M = 390


# ------------------------------------------------------------------------------------------------
# statistics
# ------------------------------------------------------------------------------------------------
def in_period(day, p: str) -> np.ndarray:
    d = pd.DatetimeIndex(day)
    a, b = PERIODS[p]
    return np.asarray((d >= pd.Timestamp(a)) & (d <= pd.Timestamp(b)))


def boot(v, day, n: int = 1000, seed: int = 0) -> tuple[float, float]:
    """95% interval of the mean, resampling whole days."""
    u, i = np.unique(np.asarray(day), return_inverse=True)
    if len(u) < 5:
        return float("nan"), float("nan")
    s, c = np.bincount(i, weights=np.asarray(v, float)), np.bincount(i)
    k = np.random.default_rng(seed).integers(0, len(u), (n, len(u)))
    return tuple(float(x) for x in np.percentile(s[k].sum(1) / c[k].sum(1), [2.5, 97.5]))


def sharpe(x) -> float:
    x = np.asarray(x, float)
    return float(x.mean() / x.std() * 252**0.5) if len(x) and x.std() > 0 else float("nan")


def cell(v: pd.Series, day: pd.Series) -> dict:
    lo, hi = boot(v, day)
    return {"n": len(v), "mean": float(np.mean(v)) if len(v) else float("nan"), "lo": lo, "hi": hi}


def fmt(c: dict) -> str:
    return f"{c['mean']:+.1f} [{c['lo']:+.1f}, {c['hi']:+.1f}] (n {c['n']:,})" if c["n"] else "none"


# ------------------------------------------------------------------------------------------------
# index minute bars
# ------------------------------------------------------------------------------------------------
def to_matrix(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Minute bars -> (session x 390) matrices, NaN where a minute has no bar."""
    df = df[~df.index.duplicated()].sort_index()
    ix = pd.DatetimeIndex(df.index).tz_convert("America/New_York")
    m = np.asarray(ix.hour * 60 + ix.minute - 570)
    keep = (m >= 0) & (m < M)
    df, m, day = df[keep], m[keep], np.asarray(ix.date)[keep]
    days = np.unique(day)
    check_no_holdout(days)
    r = np.searchsorted(days, day)
    out: dict[str, np.ndarray] = {}
    for c in ("open", "high", "low", "close", "volume"):
        x = np.full((len(days), M), np.nan)
        x[r, m] = df[c].to_numpy(float)
        out[c] = x
    out["n"] = np.isfinite(out["close"]).sum(1)
    out["days"] = days.astype("datetime64[ns]")
    return out


def load_index(sym: str) -> dict[str, np.ndarray]:
    c = get_settings().cache_dir
    old = sorted((c / ("sip_split_archive" if sym == "SPY" else "sip_split_archive_r12") / sym).glob("*.parquet"))
    a, b = (d.isoformat() for d in PERIODS["2024-26"])
    new = [p for p in sorted((c / "sip_split" / sym).glob("*.parquet")) if a <= p.stem <= b]
    if len(old) != 8 or not new:
        raise FileNotFoundError(f"{sym}: need 2016-2023 yearly files and 2024+ daily files in {c}")
    return to_matrix(pd.concat([pd.read_parquet(p) for p in old + new]))


def load_unseen(sym: str) -> dict[str, np.ndarray]:
    files = sorted((get_settings().cache_dir / "sip_split_archive_r12" / sym).glob("*.parquet"))
    if len(files) != 11:
        raise FileNotFoundError(f"{sym}: need yearly files 2016-2026 in sip_split_archive_r12")
    a = to_matrix(pd.concat([pd.read_parquet(p) for p in files]))
    a["n"] = np.where(a["n"] >= 340, M, a["n"])  # thinner funds have minutes without trades; early closes stay below 340
    return a


def noise_trades(a: dict, look: int = 14, step: int = 30, mult: float = 1.0, start: int = 30, delay: int = 0) -> pd.DataFrame:
    """One row per trade: day, side, entry/exit minute and price, `g` gross bps, `move` = the move since
    yesterday's close in the trade's direction at the decision (the strength measure)."""
    cl = pd.DataFrame(a["close"]).ffill(axis=1).to_numpy()
    op = pd.DataFrame(a["open"]).bfill(axis=1).ffill(axis=1).to_numpy()
    o0, pc = op[:, 0], np.r_[np.nan, cl[:-1, -1]]
    sig = pd.DataFrame(np.abs(cl / o0[:, None] - 1)).rolling(look, min_periods=look).mean().shift(1).to_numpy() * mult
    vol = np.nan_to_num(a["volume"])
    pv = np.nan_to_num((a["high"] + a["low"] + a["close"]) / 3) * vol
    vwap = np.cumsum(pv, 1) / np.maximum(np.cumsum(vol, 1), 1)
    up = np.maximum(o0, pc)[:, None] * (1 + sig)
    dn = np.minimum(o0, pc)[:, None] * (1 - sig)
    rows: list[dict] = []
    for d in range(look + 1, len(o0)):
        if a["n"][d] < 380 or not np.isfinite(sig[d, start - 1]):  # short sessions are skipped
            continue
        pos = 0
        for m in range(start, M - delay, step):
            p = cl[d, m - 1]
            want = 1 if p > max(up[d, m - 1], vwap[d, m - 1]) else -1 if p < min(dn[d, m - 1], vwap[d, m - 1]) else 0
            if want == pos:
                continue
            x = op[d, m + delay]
            if pos:
                rows[-1].update(xp=x, xm=m + delay)
            if want:
                rows.append({"day": a["days"][d], "side": want, "em": m + delay, "ep": x, "move": (p / pc[d] - 1) * want})
            pos = want
        if pos:
            rows[-1].update(xp=cl[d, -1], xm=M)
    t = pd.DataFrame(rows, columns=["day", "side", "em", "ep", "move", "xp", "xm"])
    t["g"] = t["side"] * (t["xp"] / t["ep"] - 1) * 1e4
    return t


def pooled(a: dict) -> pd.DataFrame:
    """The same rules checked at ten different clock offsets, so no single lucky minute decides the result."""
    return pd.concat([noise_trades(a, start=30 + k).assign(offset=k) for k in OFFSETS], ignore_index=True)


def daily(t: pd.DataFrame, days, size=1.0, cost: float = INDEX_COST) -> pd.Series:
    """Daily bps with the capital split evenly over the ten offsets."""
    return ((t["g"] - cost) * size).groupby(t["day"]).sum().div(len(OFFSETS)).reindex(pd.DatetimeIndex(days)).fillna(0.0)


def simple_rules(a: dict) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Other one-trade-a-day index ideas: name -> (side per session, return per session)."""
    cl = pd.DataFrame(a["close"]).ffill(axis=1).to_numpy()
    op = pd.DataFrame(a["open"]).bfill(axis=1).ffill(axis=1).to_numpy()
    pc = np.r_[np.nan, cl[:-1, -1]]
    day_ret = cl[:, -1] / pc - 1
    vol = pd.Series(day_ret).rolling(20).std().shift(1).to_numpy()
    prev = pd.Series(day_ret).shift(1)

    def ret(m):
        return cl[:, -1] / op[:, m] - 1

    def big(x, k):
        return np.where(np.abs(x) > k * vol, np.sign(x), 0.0)

    gap = op[:, 0] / pc - 1
    out = {
        "first 30 min -> last 30 min": (np.sign(cl[:, 29] / pc - 1), ret(360)),
        "day so far -> last 30 min": (np.sign(cl[:, 359] / pc - 1), ret(360)),
        "gap fade (>0.5 sd)": (-big(gap, 0.5), ret(1)),
        "gap follow (>1 sd)": (big(gap, 1), ret(1)),
        "buy after a >1 sd down day": (np.where(prev < -vol, 1.0, 0.0), ret(1)),
        "buy after 3 down days": (np.where(prev.rolling(3).max() < 0, 1.0, 0.0), ret(1)),
    }
    for m in (5, 15, 30):
        out[f"first {m} min direction -> close"] = (np.sign(cl[:, m - 1] / op[:, 0] - 1), ret(m))
    for m, lab in ((60, "10:30"), (120, "11:30"), (180, "12:30"), (240, "13:30")):
        for k in (1, 2):
            out[f"move >{k} sd by {lab} -> close"] = (big(cl[:, m - 1] / pc - 1, k), ret(m))
    return out


def index_study(progress=print) -> tuple[list[dict], list[str]]:
    log: list[dict] = []
    md: list[str] = []

    def add(name: str, t: pd.DataFrame, desc: str) -> dict:
        net = t["g"] - INDEX_COST
        c = {p: cell(net[in_period(t["day"], p)], t["day"][in_period(t["day"], p)]) for p in PERIODS}
        log.append({"name": name, "cells": c, "days": {p: t["day"][in_period(t["day"], p)].nunique() for p in PERIODS},
                    "gross": {p: float(t["g"][in_period(t["day"], p)].mean()) for p in PERIODS}, "cost": INDEX_COST, "desc": desc})
        return c

    head = "| | " + " | ".join(PERIODS) + " |\n|---|" + "---|" * len(PERIODS)
    pools, mats = {}, {}
    md += ["### Published rules, unchanged (net bps per trade, 1 bp round trip)", "", head]
    for s in INDEXES:
        progress(f"index {s}")
        a = mats[s] = load_index(s)
        c = add(f"r12-noise-{s}", noise_trades(a), "published noise-area rules")
        md.append(f"| {s} | " + " | ".join(fmt(c[p]) for p in PERIODS) + " |")
    variants = [("half band", {"mult": 0.5}), ("1.5x band", {"mult": 1.5}), ("2x band", {"mult": 2.0}), ("3x band", {"mult": 3.0}),
                ("60-day band", {"look": 60}), ("every 15 min", {"step": 15}), ("every 60 min", {"step": 60}), ("fill 5 min late", {"delay": 5})]
    md += ["", "### Is it the settings or the clock?", "", head]
    for s in INDEXES:
        for lab, kw in variants:
            c = add(f"r12-noise-{s}-{lab.replace(' ', '_')}", noise_trades(mats[s], **kw), f"noise area, {lab}")
            if s == "QQQ":
                md.append(f"| QQQ, {lab} | " + " | ".join(fmt(c[p]) for p in PERIODS) + " |")
        pools[s] = pooled(mats[s])
        c = add(f"r12-noise-{s}-10clocks", pools[s], "noise area, average of ten clock offsets")
        md.append(f"| **{s}, average of ten clock offsets** | " + " | ".join(fmt(c[p]) for p in PERIODS) + " |")
    progress("strength and sizing")
    md += ["", "### Strength: only trade when the index has already moved this much since yesterday's close", "",
           "Net bps per trade / Sharpe, ten clock offsets.", "", head]
    chosen = {}
    for s in ("QQQ", "SPY"):
        t, best = pools[s], (-9.0, 0.0)
        for c0 in CUTOFFS:
            k = t[t["move"] > c0]
            c = add(f"r12-strength-{s}-{100 * c0:g}pct", k, f"noise area, ten clocks, move since prior close > {c0:.2%}")
            x = daily(k, mats[s]["days"])
            sh = {p: sharpe(x[in_period(x.index, p)]) for p in PERIODS}
            best = max(best, (sh["2016-21"], c0))
            md.append(f"| {s} > {c0:.2%} | " + " | ".join(f"{c[p]['mean']:+.1f} / {sh[p]:+.2f}" for p in PERIODS) + " |")
        chosen[s] = best[1]
    md += ["", f"Best cutoff on 2016-21: QQQ {chosen['QQQ']:.2%}, SPY {chosen['SPY']:.2%}.", ""]
    t, cut = pools["QQQ"], chosen["QQQ"]
    md += ["### QQQ: betting more on strong trades (position as a multiple of the account)", "",
           "Yearly return / worst drawdown / worst day.", "", "| Sizing | Round trip | " + " | ".join(PERIODS) + " |",
           "|---|---|" + "---|" * len(PERIODS)]
    for lab, weak, strong in (("always 1x", 1, 1), ("always 4x", 4, 4), ("strong only, 1x", 0, 1), ("weak 1x, strong 4x", 1, 4),
                              ("strong only, 4x", 0, 4)):
        for cost in (1.0, 2.0, 4.0):
            x = daily(t, mats["QQQ"]["days"], np.where(t["move"] > cut, strong, weak), cost) / 1e4
            o = []
            for p in PERIODS:
                y = x[in_period(x.index, p)]
                e = (1 + y).cumprod()
                o.append(f"{e.iloc[-1] ** (252 / len(y)) - 1:+.1%} / {(e / e.cummax().clip(lower=1) - 1).min():.1%} / {y.min():.1%}")
            md.append(f"| {lab} | {cost:g} bps | " + " | ".join(o) + " |")
    x = daily(t, mats["QQQ"]["days"])
    y = x[in_period(x.index, "2024-26")]
    md += ["", f"QQQ, all trades, ten clocks: t = {x.mean() / x.std() * len(x) ** 0.5:.2f} over the whole sample and "
               f"{y.mean() / y.std() * len(y) ** 0.5:.2f} in 2024-26. At the 2024-26 rate it would take about "
               f"{(2 * y.std() / y.mean()) ** 2 / 252:.0f} years of new data to tell it from luck.", ""]
    md += ["### Other index ideas (net bps per trade)", "", head]
    good = 0
    for s in INDEXES:
        a = mats[s]
        for lab, (side, r) in simple_rules(a).items():
            ok = (a["n"] >= 380) & np.isfinite(side) & (side != 0) & np.isfinite(r)
            z = pd.DataFrame({"day": pd.DatetimeIndex(a["days"][ok]), "g": side[ok] * r[ok] * 1e4})
            c = add(f"r12-rule-{s}-{lab.replace(' ', '_')}", z, lab)
            good += all(c[p]["lo"] > 0 for p in PERIODS)
            if s == "QQQ":
                md.append(f"| QQQ {lab} | " + " | ".join(fmt(c[p]) for p in PERIODS) + " |")
    md += ["", f"Rules with an interval above zero in all three periods, over all three funds: {good} of {len(INDEXES) * len(simple_rules(a))}.", ""]
    return log, md


def robustness_study(progress=print) -> tuple[list[dict], list[str]]:
    """Is the QQQ lead overfitted? Year by year, without its best days, and on funds never tested before."""
    a = load_index("QQQ")
    x = daily(pooled(a), a["days"]) * 10  # dollars a day on $100,000
    md = ["### QQQ by year (dollars on $100,000, ten clock offsets, 1 bp round trip)", "",
          "| Year | Result | Without its best 5 days |", "|---|---|---|"]
    md += [f"| {y} | {g.sum():+,.0f} | {g.sum() - g.nlargest(5).sum():+,.0f} |" for y, g in x.groupby(x.index.year)]
    rest = x[x.index.year != 2018]
    top = x.nlargest(10)
    late = x[in_period(x.index, "2024-26")]
    md += ["", f"The best 10 days made {top.sum() / x.sum():.0%} of the total. The best was {top.index[0].date()} ({top.iloc[0]:+,.0f}); without it, "
               f"2024-26 falls from {late.sum():+,.0f} to {late.sum() - late.max():+,.0f}. Without 2018 the t-stat is "
               f"{rest.mean() / rest.std() * len(rest) ** 0.5:.2f}.", "",
           "### Same rules on funds never tested before (net bps per trade)", "",
           "| Fund | " + " | ".join(PERIODS) + " | t, all years | Years up |", "|---|" + "---|" * (len(PERIODS) + 2)]
    log = []
    for s in UNSEEN:
        progress(f"unseen fund {s}")
        a = load_unseen(s)
        t = pooled(a)
        k = {p: in_period(t["day"], p) for p in PERIODS}
        c = {p: cell(t["g"][k[p]] - INDEX_COST, t["day"][k[p]]) for p in PERIODS}
        x = daily(t, a["days"])
        md.append(f"| {s} | " + " | ".join(fmt(c[p]) for p in PERIODS) + f" | {x.mean() / x.std() * len(x) ** 0.5:+.2f} | "
                  f"{int((x.groupby(x.index.year).sum() > 0).sum())} of 11 |")
        log.append({"name": f"r12-unseen-{s}", "cells": c, "days": {p: t["day"][k[p]].nunique() for p in PERIODS},
                    "gross": {p: float(t["g"][k[p]].mean()) for p in PERIODS}, "cost": INDEX_COST, "desc": "noise area, ten clocks, fund not tested before"})
    return log, md + [""]


# ------------------------------------------------------------------------------------------------
# stocks: filter pairs and a strength score
# ------------------------------------------------------------------------------------------------
FEATURES = ["gap", "adr", "r1", "r5", "r20", "hi252", "earn", "beta", "move", "rvol", "rel", "sec", "breadth",
            "m_vol20", "m_r1", "m_r5", "m_trend", "m_gap", "m_move", "m_day"]


def stock_panel() -> pd.DataFrame:
    """One row per member and session: features known at 09:45, `y` = beta-hedged return 09:46 -> 15:55 in bps, `cost` in bps."""
    from . import exp_r11 as X
    from .r10 import load_earnings
    from .signals import rolling_mean_prior

    snap = load_snapshot()
    bad = pd.MultiIndex.from_frame(snap[["symbol", "day"]]).isin([(s, pd.Timestamp(d)) for s, d in X.BAD_ROWS])
    snap, _ = repair_breaks(snap[~bad], KNOWN_BREAKS | X.EXTRA_BREAKS)
    w = build_wide(snap, session_closes())
    f, sp, beta = w.f, w.spy, ensure_beta(w)

    def lag(v, k=1):
        return np.r_[np.full(k, np.nan), v[:-k]]

    def wide(v):
        return np.repeat(np.asarray(v, float)[:, None], w.N, 1)

    with np.errstate(invalid="ignore", divide="ignore"):
        pc, spc = w.shift(f["close"], 1), lag(sp["close"])
        adr = rolling_mean_prior((f["high"] - f["low"]) / f["close"], 14, 10)
        mret = pd.Series(sp["close"] / spc - 1)
        earn = np.zeros((w.D, w.N))
        ev, _ = load_earnings(w)
        for c, p, t in zip(ev["col"], ev["post"], ev["t"]):  # filed since yesterday's close and before today's open
            if t.hour * 60 + t.minute < 570 or t.hour >= 16:
                earn[p, c] = 1.0
        m_day = sp["p0945"] / spc - 1
        rel = f["p0945"] / pc - 1 - beta * m_day[:, None]
        val = w.member & np.isfinite(rel)
        g = {
            "gap": (f["open"] / pc - 1) / adr, "adr": adr, "r1": (pc / w.shift(f["close"], 2) - 1) / adr,
            "r5": (pc / w.shift(f["close"], 6) - 1) / adr, "r20": (pc / w.shift(f["close"], 21) - 1) / adr,
            "hi252": pc / pd.DataFrame(f["high"]).rolling(252, min_periods=200).max().shift(1).to_numpy() - 1,
            "earn": earn, "beta": beta, "move": (f["p0945"] / f["open"] - 1) / adr,
            "rvol": f["vol_0945"] / rolling_mean_prior(f["vol_0945"], 20, 12), "rel": rel / adr,
            "sec": loo_sector_mean(np.where(val, rel, np.nan), val, w.sector) / adr,
            "breadth": wide(np.nanmean(np.where(val, (f["p0945"] > pc).astype(float), np.nan), 1)),
            "m_vol20": wide(mret.rolling(20).std().shift(1)), "m_r1": wide(mret.shift(1)), "m_r5": wide(spc / lag(sp["close"], 6) - 1),
            "m_trend": wide(spc / pd.Series(sp["close"]).rolling(200).mean().shift(1).to_numpy() - 1),
            "m_gap": wide(sp["open"] / spc - 1), "m_move": wide(sp["p0945"] / sp["open"] - 1), "m_day": wide(m_day),
        }
        g["y"] = ((f["p1555"] / f["p0946"] - 1) - beta * (sp["p1555"] / sp["p0946"] - 1)[:, None]) * 1e4
        g["cost"] = (np.maximum(2.0, 0.1 * f["atr_open"] / f["p0946"] * 1e4)
                     + np.maximum(2.0, 0.1 * f["atr_close"] / f["p1555"] * 1e4))
    di, si = np.nonzero(w.member & np.isfinite(g["y"]) & np.isfinite(g["cost"]) & np.isfinite(adr) & np.isfinite(beta))
    d = pd.DataFrame({k: v[di, si].astype("float32") for k, v in g.items()})
    d["day"] = pd.to_datetime(w.days)[di]
    d["symbol"] = np.array(w.syms)[si]
    return d


def filter_pairs(d: pd.DataFrame, min_n: int = 200, min_days: int = 30, top: int = 50) -> tuple[pd.DataFrame, dict]:
    """Every pair of simple filters, long and short, ranked by t on 2016-21, then read on the later periods."""
    disc = in_period(d["day"], "2016-21")
    masks = {}
    for f in ("gap", "move", "rvol", "r1", "r5", "r20", "hi252", "rel", "sec", "breadth", "m_day", "m_vol20", "adr"):
        q = d.loc[disc, f].quantile([0.02, 0.1, 0.9, 0.98]).to_numpy()
        v = d[f].to_numpy()
        masks |= {(f, "lowest 2%"): v <= q[0], (f, "lowest 10%"): v <= q[1], (f, "top 10%"): v >= q[2], (f, "top 2%"): v >= q[3]}
    masks["earn", "today"] = d["earn"].to_numpy() > 0
    y, c = d["y"].to_numpy(float), d["cost"].to_numpy(float)
    codes = np.unique(d["day"], return_inverse=True)[1]
    later = {p: in_period(d["day"], p) for p in ("2022-23", "2024-26")}
    rows = []
    for a, b in itertools.combinations(masks, 2):
        both = masks[a] & masks[b]
        m = both & disc
        n = int(m.sum())
        if a[0] == b[0] or n < min_n or len(np.unique(codes[m])) < min_days:
            continue
        for side in (1, -1):
            v = side * y[m] - c[m]
            dev = np.bincount(codes[m], weights=v - v.mean())
            rows.append({"rule": f"{'long' if side > 0 else 'short'}: {' '.join(a)} and {' '.join(b)}", "n": n,
                         "2016-21": v.mean(), "t": v.mean() / ((dev**2).sum() ** 0.5 / n), "side": side, "a": a, "b": b})
    r = pd.DataFrame(rows).sort_values("t", ascending=False, ignore_index=True)
    best = r.head(top).copy()
    for p, k in later.items():
        o = [(best.side[i] * y[z] - c[z]) for i in best.index for z in [np.flatnonzero(masks[best.a[i]] & masks[best.b[i]] & k)]]
        best[p], best[f"n {p}"] = [x.mean() if len(x) else np.nan for x in o], [len(x) for x in o]
    info = {"tried": len(r), "share_positive": float((r["2016-21"] > 0).mean()), "both_later": int(((best["2022-23"] > 0) & (best["2024-26"] > 0)).sum()),
            "means": {p: float(best[p].mean()) for p in PERIODS}, "top": len(best)}
    return best, info


def strength_model(d: pd.DataFrame, seeds: int = 3, first_year: int = 2019) -> pd.DataFrame:
    """Walk-forward: each year is scored by models trained on earlier years only. Adds `net` in the predicted
    direction and `edge` = predicted size minus cost, the strength score."""
    import lightgbm as lgb

    scale = (d["adr"].to_numpy(float) * 1e4).clip(50)
    y = (d["y"].to_numpy(float) / scale).clip(-3, 3)
    yr = d["day"].dt.year.to_numpy()
    pred = np.full(len(d), np.nan)
    for year in range(first_year, int(yr.max()) + 1):
        tr = (d["day"] < pd.Timestamp(year, 1, 1) - pd.Timedelta(days=5)).to_numpy()
        te = yr == year
        if not te.any() or not tr.any():
            continue
        ms = [lgb.LGBMRegressor(n_estimators=250, learning_rate=0.03, num_leaves=31, min_child_samples=2000, subsample=0.5,
                                subsample_freq=1, colsample_bytree=0.5, reg_lambda=20, random_state=s, n_jobs=4, verbose=-1)
              .fit(d.loc[tr, FEATURES], y[tr]) for s in range(seeds)]
        pred[te] = np.mean([m.predict(d.loc[te, FEATURES]) for m in ms], 0) * scale[te]
    out = d[["day", "symbol", "y", "cost"]].assign(pred=pred)[np.isfinite(pred)]
    out["gross"] = np.sign(out["pred"]) * out["y"]
    out["net"] = out["gross"] - out["cost"]
    out["edge"] = out["pred"].abs() - out["cost"]
    return out


def stock_study(progress=print) -> tuple[list[dict], list[str]]:
    progress("stock panel")
    d = stock_panel()
    check_no_holdout(d["day"].dt.date.unique())
    progress(f"filter pairs on {len(d):,} stock-days")
    best, info = filter_pairs(d)
    md = ["### Stocks: every pair of filters (09:46 to 15:55, beta-hedged, net bps)", "",
          f"{info['tried']:,} pairs and sides tried. {info['share_positive']:.0%} made money on 2016-21. The best {info['top']} of them averaged "
          f"**{info['means']['2016-21']:+.1f}** on 2016-21, then **{info['means']['2022-23']:+.1f}** in 2022-23 and "
          f"**{info['means']['2024-26']:+.1f}** in 2024-26. Positive in both later periods: {info['both_later']} of {info['top']}.", "",
          "| Best 10 on 2016-21 | 2016-21 (n) | 2022-23 (n) | 2024-26 (n) |", "|---|---|---|---|"]
    md += [f"| {r['rule']} | {r['2016-21']:+.0f} ({r['n']}) | {r['2022-23']:+.0f} ({r['n 2022-23']}) | {r['2024-26']:+.0f} ({r['n 2024-26']}) |"
           for _, r in best.head(10).iterrows()]
    log = [{"name": "r12-stock-filter-pairs", "summary": True, "tried": info["tried"], "mean": info["means"],
            "desc": f"{info['tried']} filter pairs x side ranked on 2016-21; this row is the mean of the best {info['top']}, "
                    f"{info['both_later']} positive in both later periods"}]
    progress("strength model")
    s = strength_model(d)
    per = {"2019-21": in_period(s["day"], "2016-21"), "2022-23": in_period(s["day"], "2022-23"), "2024-26": in_period(s["day"], "2024-26")}
    md += ["", "### Stocks: a model's strength score (net bps, beta-hedged; each year scored by models trained on earlier years)", "",
           "| Strongest | " + " | ".join(per) + " |", "|---|---|---|---|"]
    for frac in (1.0, 0.1, 0.03, 0.01, 0.003, 0.001):
        k = (s["edge"] >= s["edge"].quantile(1 - frac)).to_numpy() if frac < 1 else np.ones(len(s), bool)
        c = {p: cell(s["net"][k & m], s["day"][k & m]) for p, m in per.items()}
        md.append(f"| {frac:.1%} | " + " | ".join(fmt(c[p]) for p in per) + " |")
        log.append({"name": f"r12-stock-strength-top{100 * frac:g}pct", "cells": dict(zip(PERIODS, c.values())),
                    "days": dict(zip(PERIODS, (s["day"][k & m].nunique() for m in per.values()))),
                    "gross": dict(zip(PERIODS, (float(s["gross"][k & m].mean()) for m in per.values()))),
                    "cost": float(s["cost"][k].mean()), "desc": f"walk-forward LightGBM (2019 on), strongest {frac:.1%} of stock-days, beta-hedged"})
    return log, md + [""]


# ------------------------------------------------------------------------------------------------
# runner
# ------------------------------------------------------------------------------------------------
def write_log(rows: list[dict]) -> int:
    """One line per configuration and period, in the shared experiments.csv columns (units: bps)."""
    now, rev, n = datetime.now().isoformat(timespec="seconds"), _git_sha(), 0
    with LOG_FILE.open("a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        for r in rows:
            for p, (a, b) in PERIODS.items():
                span, desc = f"{a}..{b}", f"R12 {r['desc']} (exploratory; units: bps of position, not R)"
                if r.get("summary"):
                    w.writerow([now, rev, r["name"], span, False, r["tried"], "", "", "", "", round(r["mean"][p], 4), *["nan"] * 6, "", desc])
                else:
                    c, days = r["cells"][p], max(1, r["days"][p])
                    w.writerow([now, rev, r["name"], span, False, c["n"], c["n"], round(c["n"] / days, 2), round(r["gross"][p], 4), round(r["cost"], 4),
                                round(c["mean"], 4), round(c["lo"], 4), round(c["hi"], 4), *["nan"] * 4, "", desc])
                n += 1
    return n


def run(part: str = "all", progress=print, log: bool = True) -> str:
    rows, md = [], []
    for name, fn in (("index", index_study), ("robustness", robustness_study), ("stocks", stock_study)):
        if part in ("all", name):
            r, m = fn(progress)
            rows, md = rows + r, md + m
    if log:
        progress(f"{write_log(rows)} rows added to {LOG_FILE.name}")
    return "\n".join([*md, f"Configurations logged: {len(rows)}."])
