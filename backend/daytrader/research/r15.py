"""R15 runner: build the trade samples, download their bid and ask, and compare measured costs with the assumed ones. Rules: `exp_r15.py`."""

from __future__ import annotations

import csv
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from datetime import date, datetime, timedelta
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from ..data.quotes import QuoteStore, default_path, ns
from . import exp_r15 as X
from .experiments import LOG_FILE, _git_sha
from .fills import gap_bps, market_price, shares_shown, trade_bps, usable

NY = "America/New_York"
SEC = 10**9
MARKET, STOP, TARGET = "market", "stop", "target"


def folder() -> Path:
    return default_path().parent


def at(day: date, hhmm: str) -> int:
    return ns(pd.Timestamp(f"{day} {hhmm}", tz=NY))


def period_of(day: date) -> str | None:
    return next((p for p, (a, b) in X.PERIODS.items() if a <= day <= b), None)


@lru_cache(maxsize=4096)
def asof(sym: str, year: int) -> str | None:
    """The date that resolves a renamed ticker, exactly as the cached bars were requested."""
    from .universe_sp500 import asof_for

    if sym in X.MAP_FUNDS:
        return None
    lo, hi = (date(year, 1, 1), date(year, 12, 31)) if year < 2024 else (date(2024, 1, 2), X.END)
    d = asof_for(sym, lo, hi)
    return d.isoformat() if d else None


# ------------------------------------------------------------------------------------------------
# A. the cost map
# ------------------------------------------------------------------------------------------------
def spread_out(pool: list, n: int, rng: np.random.Generator) -> list:
    """n items, one at random from each of n equal stretches of the ordered pool."""
    return [c[rng.integers(len(c))] for c in np.array_split(np.array(pool, dtype=object), n)]


def map_points() -> pd.DataFrame:
    """symbol, day, hhmm, dollar-volume tenth (0 = least traded, -1 = fund), wild (a wide-range day)."""
    from ..data.daily import load_daily_r11
    from .panel import session_closes
    from .r13 import naive
    from .universe_sp500 import members_on, tickers_between

    rng = np.random.default_rng(X.SEED)
    spy = naive(load_daily_r11("SPY", "split"))
    full = sorted(d for d, c in session_closes().items() if c == 960 and pd.Timestamp(d) in spy.index)[20:]
    rng_day = ((spy["high"] - spy["low"]) / spy["close"]).reindex(pd.DatetimeIndex(full))
    wide = (rng_day >= rng_day.quantile(0.9)).to_numpy()
    days = [(d, False) for d in spread_out([d for d, w in zip(full, wide) if not w], X.MAP_CALM, rng)]
    days += [(d, True) for d in spread_out([d for d, w in zip(full, wide) if w], X.MAP_WILD, rng)]
    dv = {}
    for s in tickers_between(X.START, X.END):
        b = naive(load_daily_r11(s, "split"))
        dv[s] = (b["close"] * b["volume"]).rolling(20).mean().shift(1).reindex(pd.DatetimeIndex([d for d, _ in days]))
    dv = pd.DataFrame(dv)
    rows = []
    for d, w in sorted(days):
        v = dv.loc[pd.Timestamp(d)].reindex(members_on(d)).dropna().sort_values()
        for k, part in enumerate(np.array_split(v.index.to_numpy(), 10)):
            rows += [(s, d, k, w) for s in rng.choice(part, X.MAP_STOCKS // 10, replace=False)]
        rows += [(s, d, -1, w) for s in X.MAP_FUNDS]
    out = pd.DataFrame(rows, columns=["symbol", "day", "tenth", "wild"]).merge(pd.DataFrame({"hhmm": X.MAP_TIMES}), how="cross")
    out["t"] = [at(d, h) for d, h in zip(out["day"], out["hhmm"])]
    return out


# ------------------------------------------------------------------------------------------------
# B. our trades
# ------------------------------------------------------------------------------------------------
COLS = ["strategy", "symbol", "day", "exit_day", "side", "entry", "exit", "stop", "target", "risk", "slip", "old_net", "entry_t", "exit_t", "exit_how"]


def sample_tickers() -> list[str]:
    from .universe_sp500 import tickers_between

    names = [s for s in tickers_between(X.START, X.END) if s != "SPY"]
    return sorted(np.random.default_rng(X.SEED).choice(names, X.TICKERS, replace=False))


def intraday_trades(sym: str, bars: pd.DataFrame, closes: dict, member) -> list[tuple]:
    """Every ORB and VWAP trade at bar prices (no cost), with the moment of each fill."""
    from ..costs import DEFAULT_COST
    from ..indicators import prepare
    from ..ml.features import add_context_columns
    from .r8 import FastLabeler, h1_strategies

    df = add_context_columns(prepare(bars, closes=closes))
    lab, rows = FastLabeler(df), []
    for strat in h1_strategies():
        for s in strat.scan(df, sym, start=pd.Timestamp(X.START, tz=NY)):
            d = s.timestamp.date()
            if not member(d) or period_of(d) is None:
                continue
            i, long, side = int(lab.pos[s.timestamp]), s.side == "long", 1 if s.side == "long" else -1
            slip = DEFAULT_COST.slippage_bps(s.features.get("atr_pct"))
            g, o = lab.fill(i, s.side, s.stop, s.target, 0.0), lab.fill(i, s.side, s.stop, s.target, slip)
            if isinstance(g, str) or isinstance(o, str):
                continue
            j = lab.label(i, long, g[1], s.stop, s.target)[2]
            start = ns(df.index[j])
            how, t = {"time": (MARKET, start + 60 * SEC), "target": (TARGET, start),
                      "stop": (MARKET if (lab.o[j] <= s.stop if long else lab.o[j] >= s.stop) else STOP, start)}[g[0]]
            rows.append((s.strategy, sym, d, d, side, g[1], g[2], s.stop, s.target, s.risk_per_share, slip,
                         float(trade_bps(side, o[1], o[2])), ns(df.index[i + 1]), t, how))
    return rows


def dip_trades(sym: str, daily: pd.DataFrame, member, minute_bars: pd.DataFrame) -> list[tuple]:
    """RSI(2) dips on repaired split-adjusted daily bars. A stop inside a day is placed in the first minute that touched it."""
    from ..strategies.daily_swing import RSI2MeanReversion, RSI2Params, prepare_daily
    from .daily import daily_rows

    if len(daily) < 201:
        return []
    rows = []
    for r in daily_rows(sym, prepare_daily(daily), X.START, X.END, RSI2MeanReversion(RSI2Params(side="long")), baseline_draws=0):
        if r["skip_reason"] or r["exit_kind"] == "close" or not member(r["timestamp"].date()):
            continue  # a trade cut off by the end of the data has no real exit
        d, e = r["entry_day"].date(), r["exit_day"].date()
        if period_of(d) is None:
            continue
        slip = r["slippage_bps"]
        entry, exit_ = r["entry"] / (1 + slip / 1e4), r["exit_price"] / (1 - slip / 1e4)
        how, t = MARKET, at(e, "09:30")
        if r["exit_kind"] == "stop":
            m = minute_bars.loc[str(e):str(e)] if len(minute_bars) else minute_bars
            m = m[m["low"] <= r["stop"] * (1 + 1e-6)] if len(m) else m
            how, t = STOP, ns(m.index[0]) if len(m) else at(e, "09:30")
        rows.append(("dip", sym, d, e, 1, entry, exit_, r["stop"], np.inf, r["risk"], slip, r["net_bps"], at(d, "09:30"), t, how))
    return rows


def qqq_trades() -> pd.DataFrame:
    from .r12 import M, load_index, noise_trades

    t = noise_trades(load_index("QQQ"))
    rows = []
    for r in t.itertuples():
        d = pd.Timestamp(r.day).date()
        if period_of(d) is None:
            continue
        t0 = at(d, "09:30")
        out = at(d, "15:59") + 55 * SEC if r.xm >= M else t0 + r.xm * 60 * SEC
        rows.append(("qqq_momentum", "QQQ", d, d, r.side, r.ep, r.xp, -np.inf * r.side, np.inf * r.side, np.nan, X.OLD_QQQ_BPS, r.g - 2 * X.OLD_QQQ_BPS,
                     t0 + r.em * 60 * SEC, out, MARKET))
    return pd.DataFrame(rows, columns=COLS)


def symbol_trades(sym: str) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """All trades of one ticker, its split-adjusted closes and the repaired ones (for the split factors of intraday trades and dips)."""
    from ..data.daily import load_daily_r11
    from .r13 import naive, repair, split_runs
    from .r8 import WARMUP_CAL_DAYS, load_bars
    from .universe_sp500 import membership_intervals

    iv = membership_intervals(sym)

    def member(d):
        return any(a <= d < b for a, b in iv)

    bars, closes = load_bars(sym, X.START - timedelta(days=WARMUP_CAL_DAYS), X.END)
    rows = intraday_trades(sym, bars, closes, member) if len(bars) else []
    sessions = naive(load_daily_r11("SPY", "split")).index
    daily = naive(load_daily_r11(sym, "split"))
    runs = [repair(r, sym) for r in split_runs(daily, sessions)] if len(daily) else []
    for r in runs:
        rows += dip_trades(sym, r, member, bars)
    fixed = pd.concat([r["close"] for r in runs]) if runs else pd.Series(dtype=float)
    return pd.DataFrame(rows, columns=COLS), daily["close"], fixed


def raw_closes(symbols: list[str], progress=None) -> dict[str, pd.Series]:
    """Unadjusted daily closes, downloaded once."""
    from ..data.daily import _r11_request, r11_pieces
    from ..data.historical import ArchiveDownloader
    from .r13 import naive

    p = folder() / "raw_closes.parquet"
    if not p.exists():
        dl, parts = ArchiveDownloader(per_minute=140), []
        for k, s in enumerate(symbols):
            for a, lo, hi in r11_pieces(s):
                b = _r11_request(dl, [s], "raw", a, lo, hi)[s]
                if len(b):
                    b = naive(b)
                    parts.append(pd.DataFrame({"symbol": s, "day": b.index, "close": b["close"].to_numpy()}))
            if progress and k % 40 == 39:
                progress(f"raw closes: {k + 1} of {len(symbols)}")
        p.parent.mkdir(parents=True, exist_ok=True)
        pd.concat(parts).drop_duplicates(["symbol", "day"], keep="last").to_parquet(p)
    d = pd.read_parquet(p)
    return {s: g.set_index("day")["close"] for s, g in d.groupby("symbol")}


def add_factors(t: pd.DataFrame, raw: pd.Series, close: pd.Series, fixed: pd.Series) -> pd.DataFrame:
    """Split factor = unadjusted / adjusted close of the day. Dips were found on repaired closes, intraday trades on plain ones."""
    dip, t = (t["strategy"] == "dip").to_numpy(), t.copy()
    plain, rep = (raw / close).dropna().to_dict(), (raw / fixed).dropna().to_dict()
    for col, day in (("f_entry", "day"), ("f_exit", "exit_day")):
        d = [pd.Timestamp(x) for x in t[day]]
        t[col] = [(rep if k else plain).get(x, np.nan) for k, x in zip(dip, d)]
    return t


def build_trades(progress: Callable = print, workers: int = 4) -> pd.DataFrame:
    """Every trade of the 120 tickers plus QQQ, with split factors and the sample flag. Built once."""
    p = folder() / "trades.parquet"
    if p.exists():
        return pd.read_parquet(p)
    names, parts = sample_tickers(), []
    raw = raw_closes(names, progress)
    with ProcessPoolExecutor(workers) as ex:
        for k, (s, (t, close, fixed)) in enumerate(zip(names, ex.map(symbol_trades, names))):
            if len(t):
                parts.append(add_factors(t, raw.get(s, pd.Series(dtype=float)), close, fixed))
            if k % 20 == 19:
                progress(f"trades: {k + 1} of {len(names)} tickers")
    q = qqq_trades().assign(f_entry=1.0, f_exit=1.0)
    out = mark_sample(pd.concat([*parts, q], ignore_index=True))
    p.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(p)
    return out


def mark_sample(t: pd.DataFrame) -> pd.DataFrame:
    t = t.sort_values(["strategy", "symbol", "entry_t"], kind="stable").reset_index(drop=True)
    t["period"] = [period_of(d) for d in t["day"]]
    t["gross"] = trade_bps(t["side"], t["entry"], t["exit"])
    t["risk_bps"] = t["risk"] / t["entry"] * 1e4
    t["sampled"] = t["strategy"] == "qqq_momentum"
    rng = np.random.default_rng(X.SEED)
    for (s, _), g in t.groupby(["strategy", "period"]):
        if s != "qqq_momentum":
            t.loc[rng.choice(g.index, min(X.PER_PERIOD, len(g)), replace=False), "sampled"] = True
    return t


# ------------------------------------------------------------------------------------------------
# download
# ------------------------------------------------------------------------------------------------
def stop_keys(t: pd.DataFrame) -> list[tuple]:
    s = t[t["exit_how"] == STOP]
    return [(r.symbol, r.exit_t, "long" if r.side > 0 else "short", round(r.stop * r.f_exit, 4), asof(r.symbol, r.exit_day.year))
            for r in s.itertuples() if np.isfinite(r.f_exit)]


def stop_times(t: pd.DataFrame, stops: dict) -> np.ndarray:
    """exit_t with the start of a stop minute replaced by the first trade at the stop (when one was found)."""
    out = t["exit_t"].to_numpy().copy()
    for k, r in enumerate(t.itertuples()):
        if r.exit_how == STOP and np.isfinite(r.f_exit):
            hit = stops.get((r.symbol, r.exit_t, "long" if r.side > 0 else "short", round(r.stop * r.f_exit, 4)))
            out[k] = hit if hit else out[k]
    return out


def later_open(t: pd.DataFrame, exit_t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The dips' second version: fills at the open wait until 09:35."""
    e = np.array([at(d, "09:35") for d in t["day"]])
    o = np.array([at(d, "09:30") for d in t["exit_day"]])
    return e, np.where((t["exit_how"] == MARKET) & (exit_t == o), o + 300 * SEC, exit_t)


def quote_keys(t: pd.DataFrame, exit_t: np.ndarray) -> list[tuple]:
    out = []

    def add(rows, entry, leave, delays):
        for r, a, b in zip(rows.itertuples(), entry, leave):
            for dl in delays:
                out.append((r.symbol, int(a) + dl * SEC, asof(r.symbol, r.day.year)))
                if r.exit_how != TARGET:
                    out.append((r.symbol, int(b) + dl * SEC, asof(r.symbol, r.exit_day.year)))

    add(t, t["entry_t"], exit_t, (0, X.DELAY_S))
    dip = (t["strategy"] == "dip").to_numpy()
    add(t[dip], *later_open(t[dip], exit_t[dip]), (X.DELAY_S,))
    return out


def download(progress: Callable = print) -> None:
    t = build_trades(progress)
    t = t[t["sampled"]].reset_index(drop=True)
    st = QuoteStore()
    st.fetch_stops(stop_keys(t), progress=progress)
    keys = quote_keys(t, stop_times(t, st.stops()))
    progress(f"{len(t):,} sampled trades need {len(set(keys)):,} quotes")
    st.fetch(keys, progress=progress)
    m = map_points()
    progress(f"the cost map needs {len(m):,} quotes")
    st.fetch([(r.symbol, r.t, asof(r.symbol, r.day.year)) for r in m.itertuples()], progress=progress)
    progress("download complete")


# ------------------------------------------------------------------------------------------------
# measure
# ------------------------------------------------------------------------------------------------
def look_up(q: pd.DataFrame, symbols, times) -> pd.DataFrame:
    ix = pd.MultiIndex.from_arrays([np.asarray(symbols), np.asarray(times, dtype="int64")], names=["symbol", "t"])
    missing = ~ix.isin(q.index)
    if missing.any():
        raise RuntimeError(f"{missing.sum():,} quotes are not downloaded yet: run the download first")
    return q.loc[ix].reset_index()


def measure(t: pd.DataFrame, q: pd.DataFrame, entry_t, exit_t, delay: int) -> pd.DataFrame:
    """Net bps of each trade at the bid and ask `delay` seconds after each decision."""
    side, slip = t["side"].to_numpy(), t["slip"].to_numpy() / 1e4
    target = (t["exit_how"] == TARGET).to_numpy()
    a = look_up(q, t["symbol"], np.asarray(entry_t) + delay * SEC)
    b = look_up(q, t["symbol"], np.where(target, np.asarray(entry_t), np.asarray(exit_t)) + delay * SEC)
    fe, fx = t["f_entry"].to_numpy(float), t["f_exit"].to_numpy(float)
    bar_e, bar_x = t["entry"].to_numpy(), t["exit"].to_numpy()
    ok_e, ok_x = usable(a["bid"], a["ask"]) & np.isfinite(fe), usable(b["bid"], b["ask"]) & np.isfinite(fx)
    px_e = np.where(ok_e, market_price(side > 0, a["bid"], a["ask"]) / fe, bar_e * (1 + side * slip))
    px_x = np.where(ok_x, market_price(side < 0, b["bid"], b["ask"]) / fx, bar_x * (1 - side * slip))
    # a fill more than 20% from the bar is a wrong split factor or ticker, not a cost
    far_e, far_x = np.abs(px_e / bar_e - 1) > 0.2, np.abs(px_x / bar_x - 1) > 0.2
    px_e, px_x = np.where(far_e, bar_e * (1 + side * slip), px_e), np.where(far_x, bar_x * (1 - side * slip), px_x)
    px_x = np.where(target, bar_x, px_x)
    skip = np.where(side > 0, (px_e <= t["stop"]) | (px_e >= t["target"]), (px_e >= t["stop"]) | (px_e <= t["target"]))
    size = np.where(side > 0, a["ask_size"], a["bid_size"]).astype(float)
    shown = np.array([shares_shown(s, d) for s, d in zip(size, t["day"])])
    net = trade_bps(side, px_e, px_x)
    return pd.DataFrame({"net": np.where(skip, np.nan, net), "cost": np.where(skip, np.nan, t["gross"].to_numpy() - net), "skipped": skip,
                         "fallback": (~ok_e | far_e).astype(int) + np.where(target, 0, ~ok_x | far_x),
                         "fills": np.where(target, 1, 2), "gap": np.where(ok_e, gap_bps(a["bid"], a["ask"]), np.nan),
                         "too_big": np.where(ok_e, X.ORDER / px_e / np.where(ok_e, fe, 1) > shown, False)}, index=t.index)


def day_se(v: np.ndarray, day: np.ndarray, n: int = 1000, seed: int = X.SEED) -> float:
    """Standard error of the mean, resampling whole days."""
    u, i = np.unique(day, return_inverse=True)
    s, c = np.bincount(i, weights=v), np.bincount(i)
    k = np.random.default_rng(seed).integers(0, len(u), (n, len(u)))
    return float((s[k].sum(1) / c[k].sum(1)).std())


def net_range(gross: np.ndarray, gdays, cost: np.ndarray, cdays, k: float) -> tuple[float, float, float]:
    """Mean gross of all trades minus k x the sample's mean cost, with a 95% range from both parts."""
    m = float(gross.mean() - k * cost.mean())
    w = 1.96 * (day_se(gross, gdays) ** 2 + (k * day_se(cost, cdays)) ** 2) ** 0.5
    return m, m - w, m + w


def retest(t: pd.DataFrame, meas: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per strategy version and period. `meas`: version -> measured sample of the strategies it covers."""
    rows = []
    for version, m in meas.items():
        for (s, p), g in t.groupby(["strategy", "period"]):
            x = m[(m["strategy"] == s) & (m["period"] == p) & m["cost"].notna()]
            if x.empty:
                continue
            days, xd = g["day"].astype(str).to_numpy(), x["day"].astype(str).to_numpy()
            r = {"strategy": s, "version": version, "period": p, "trades": len(g), "sample": len(x), "gross": g["gross"].mean(),
                 "old_cost": (g["gross"] - g["old_net"]).mean(), "old_net": g["old_net"].mean(), "cost": x["cost"].mean(), "cost_se": day_se(x["cost"].to_numpy(), xd),
                 "cost_median": x["cost"].median(), "gap": x["gap"].mean(), "gap_median": x["gap"].median(), "fallback": x["fallback"].sum() / x["fills"].sum(),
                 "skipped": m.loc[(m["strategy"] == s) & (m["period"] == p), "skipped"].mean(), "too_big": x["too_big"].mean()}
            for k in X.MULTIPLES:
                r[f"net{k:g}"], r[f"lo{k:g}"], r[f"hi{k:g}"] = net_range(g["gross"].to_numpy(), days, x["cost"].to_numpy(), xd, k)
                if s != "qqq_momentum":
                    r[f"netR{k:g}"], r[f"loR{k:g}"], r[f"hiR{k:g}"] = net_range((g["gross"] / g["risk_bps"]).to_numpy(), days,
                                                                             (x["cost"] / x["risk_bps"]).to_numpy(), xd, k)
            rows.append(r)
    return pd.DataFrame(rows)


def measure_all(t: pd.DataFrame, st: QuoteStore) -> dict[str, pd.DataFrame]:
    s = t[t["sampled"]].reset_index(drop=True)
    q, ex = st.quotes(), stop_times(s, st.stops())
    out = {"one second later": measure(s, q, s["entry_t"], ex, X.DELAY_S), "no delay": measure(s, q, s["entry_t"], ex, 0)}
    dip = s["strategy"] == "dip"
    out["at 09:35"] = measure(s[dip], q, *later_open(s[dip], ex[dip.to_numpy()]), X.DELAY_S)
    keep = ["strategy", "period", "day", "symbol", "gross", "risk_bps", "entry_t", "exit_how"]
    return {k: s.loc[v.index, keep].join(v) for k, v in out.items()}


# ------------------------------------------------------------------------------------------------
# report
# ------------------------------------------------------------------------------------------------
GROUPS = {"QQQ and SPY": (-1, -1), "Most traded fifth": (8, 9), "Second fifth": (6, 7), "Middle fifth": (4, 5), "Fourth fifth": (2, 3),
          "Least traded fifth": (0, 1)}


def map_table(m: pd.DataFrame, how: str) -> list[str]:
    md = ["| Group | " + " | ".join(X.MAP_TIMES) + " |", "|---|" + "---|" * len(X.MAP_TIMES)]
    for name, (a, b) in GROUPS.items():
        g = m[m["tenth"].between(a, b)].groupby("hhmm")["gap"].agg(how)
        md.append(f"| {name} | " + " | ".join(f"{g.get(h, np.nan):.1f}" for h in X.MAP_TIMES) + " |")
    return md


def verdict(r: pd.DataFrame) -> dict[str, bool]:
    r = r[r["version"] == "one second later"].set_index(["strategy", "period"])["lo1"]
    return {s: bool(all(r.get((s, p), np.nan) > 0 for p in ("2022-23", "2024-26"))) for s in X.STRATEGIES}


def report(m: pd.DataFrame, r: pd.DataFrame) -> str:
    md = ["### What a round trip costs at one moment (average bid-ask gap in bps; 1 bp = $1 on $10,000)", "", *map_table(m, "mean"), "",
          "The same, for the typical (median) stock:", "", *map_table(m, "median"), "", "Average gap by period and kind of day:", "",
          "| Group | " + " | ".join(X.PERIODS) + " | Calm days | Wide-range days |", "|---|" + "---|" * (len(X.PERIODS) + 2)]
    per = m["day"].map(period_of)
    for name, (a, b) in GROUPS.items():
        g = m["tenth"].between(a, b)
        md.append(f"| {name} | " + " | ".join(f"{m.loc[g & (per == p), 'gap'].mean():.1f}" for p in X.PERIODS)
                  + f" | {m.loc[g & ~m['wild'], 'gap'].mean():.1f} | {m.loc[g & m['wild'], 'gap'].mean():.1f} |")
    md += ["", f"Unusable lookups: {m['gap'].isna().mean():.2%} of {len(m):,}.", "", "### Measured cost of our own trades (bps a trade, round trip)", "",
           "| Strategy | Version | Period | All trades | Priced sample | Before costs | Old cost | Measured cost | Median | Net, old | Net, measured [95%] | At 1.5x | At 2x |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for x in r.itertuples():
        md.append(f"| {x.strategy} | {x.version} | {x.period} | {x.trades:,} | {x.sample:,} | {x.gross:+.1f} | {x.old_cost:.1f} | {x.cost:.1f} ± {1.96 * x.cost_se:.1f} "
                  f"| {x.cost_median:.1f} | {x.old_net:+.1f} | {x.net1:+.1f} [{x.lo1:+.1f}, {x.hi1:+.1f}] | {r.at[x.Index, 'net1.5']:+.1f} | {x.net2:+.1f} |")
    md += ["", "### The same in R (one second later)", "", "| Strategy | Period | Net R, measured [95%] | At 1.5x | At 2x |", "|---|---|---|---|---|"]
    for x in r[(r["version"] == "one second later") & (r["strategy"] != "qqq_momentum")].itertuples():
        md.append(f"| {x.strategy} | {x.period} | {x.netR1:+.3f} [{x.loR1:+.3f}, {x.hiR1:+.3f}] | {r.at[x.Index, 'netR1.5']:+.3f} | {x.netR2:+.3f} |")
    md += ["", "### Data quality", "", "| Strategy | Version | Period | Fills priced by the old model | Skipped entries | $10,000 larger than the quoted size |", "|---|---|---|---|---|---|"]
    for x in r.itertuples():
        md.append(f"| {x.strategy} | {x.version} | {x.period} | {x.fallback:.1%} | {x.skipped:.1%} | {x.too_big:.0%} |")
    md += ["", "### Verdict", "", *(f"- {s}: {'CHANGES, above zero in both later periods' if v else 'no change'}" for s, v in verdict(r).items())]
    return "\n".join(md)


def write_log(r: pd.DataFrame, path: Path = LOG_FILE) -> int:
    now, rev, n = datetime.now().isoformat(timespec="seconds"), _git_sha(), 0
    with path.open("a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\r\n")
        for i, x in r.iterrows():
            a, b = X.PERIODS[x["period"]]
            for k in X.MULTIPLES:
                w.writerow([now, rev, f"r15-{x['strategy']}-{x['version'].replace(' ', '_')}-x{k:g}", f"{a}..{b}", False, x["trades"], x["sample"], "",
                            round(x["gross"], 4), round(k * x["cost"], 4), *(round(x[f"{c}{k:g}"], 4) for c in ("net", "lo", "hi")), "", "", "", "", "",
                            f"R15 {x['strategy']} at measured bid/ask, {x['version']}, cost x{k:g} (units: bps a trade; gross of all trades, cost of the sample)"])
                n += 1
    return n


def run_all(progress: Callable = print, log: bool = True) -> tuple[str, dict]:
    t, st = build_trades(progress), QuoteStore()
    m = map_points()
    x = look_up(st.quotes(), m["symbol"], m["t"])
    m["gap"] = np.where(usable(x["bid"], x["ask"]), gap_bps(x["bid"], x["ask"]), np.nan)
    meas = measure_all(t, st)
    r = retest(t, meas)
    if log:
        progress(f"{write_log(r)} rows added to {LOG_FILE.name}")
    return report(m, r), {"map": m, "meas": meas, "retest": r, "trades": t}


def timed(t0: float) -> Callable:
    return lambda s: print(f"[{time.time() - t0:.0f}s] {s}", flush=True)
