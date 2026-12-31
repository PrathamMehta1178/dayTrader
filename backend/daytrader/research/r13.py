"""R13 runner: does holding a loser until it recovers beat selling it? Rules and judging: exp_r13.py."""

from __future__ import annotations

import csv
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np
import pandas as pd

from ..config import get_settings
from ..strategies.daily_swing import prepare_daily
from . import exp_r13 as X
from .experiments import LOG_FILE, _git_sha
from .panel import check_no_holdout
from .r12 import OFFSETS, load_index, noise_trades
from .r12_gates import frame

INDEX_DIR = "r13_index"
TIE = 1 + 1e-9  # a close equal to its average is not above it, whatever the last floating-point digit says


# ------------------------------------------------------------------------------------------------
# data
# ------------------------------------------------------------------------------------------------
@dataclass
class Panel:
    """(session x instrument) prices; NaN where there is no bar. `last` = last bar, `ended`: 0 trading, 1 merged, 2 failed."""

    days: pd.DatetimeIndex
    names: list[str]
    o: np.ndarray
    h: np.ndarray
    lo: np.ndarray
    c: np.ndarray
    member: np.ndarray
    last: np.ndarray
    ended: np.ndarray
    ind: dict[str, np.ndarray] = field(default_factory=dict)


def repair(df: pd.DataFrame, sym: str) -> pd.DataFrame:
    """Undo known false price jumps (see exp_r13). `df` is one run, naive session dates."""
    df = df[~df.index.isin([pd.Timestamp(d) for s, d in X.BAD_ROWS if s == sym])].copy()
    cols = ["open", "high", "low", "close"]
    for days, col in ((X.BREAKS, "open"), (X.NEUTRAL_DAYS, "close")):
        for d in sorted(pd.Timestamp(d) for s, d in days if s == sym):
            i = df.index.get_indexer([d])[0]
            if i > 0:
                df.iloc[:i, df.columns.get_indexer(cols)] *= df[col].iat[i] / df["close"].iat[i - 1]
    return df


def split_runs(df: pd.DataFrame, sessions: pd.DatetimeIndex) -> list[pd.DataFrame]:
    p = sessions.get_indexer(df.index)
    df, p = df[p >= 0], p[p >= 0]
    cut = np.flatnonzero((np.diff(p) > X.MAX_GAP + 1) | (np.diff(df["seg"].to_numpy()) != 0)) + 1
    return [df.iloc[a:b] for a, b in zip(np.r_[0, cut], np.r_[cut, len(df)]) if b > a]


def build_panel(bars: dict[str, pd.DataFrame], sessions: pd.DatetimeIndex, member) -> Panel:
    """`bars`: ticker -> daily OHLC + seg; `member(ticker, sessions)` -> bool per session."""
    D, cols, names, last, ended = len(sessions), [], [], [], []
    for sym, df in bars.items():
        m = np.asarray(member(sym, sessions))
        for run in split_runs(df, sessions):
            p = sessions.get_indexer(run.index)
            if not m[p].any():
                continue
            run = repair(run, sym)
            p = sessions.get_indexer(run.index)
            x = prepare_daily(run[["open", "high", "low", "close"]])
            a = np.full((9, D), np.nan)
            for r, c in enumerate(("open", "high", "low", "close", "sma5", "sma200", "rsi2", "atr14")):
                a[r, p] = x[c]
            a[8, p] = x["close"].rolling(20).max().shift(1)
            cols.append((a, m))
            names.append(f"{sym}@{run.index[0].date()}")
            last.append(p[-1])
            key = (sym, str(run.index[-1].date()))
            ended.append(0 if p[-1] >= D - 1 - X.MAX_GAP else 2 if key in X.FAILED else 1)
    A = np.stack([a for a, _ in cols], 2)
    return Panel(sessions, names, A[0], A[1], A[2], A[3], np.stack([m for _, m in cols], 1), np.array(last), np.array(ended),
                 {"sma5": A[4], "sma200": A[5], "rsi2": A[6], "atr14": A[7], "hh": A[8]})


def naive(df: pd.DataFrame) -> pd.DataFrame:
    return df.set_axis(pd.DatetimeIndex(df.index).tz_localize(None).normalize())


def load_panel() -> tuple[Panel, pd.DataFrame]:
    """The S&P 500 panel and SPY's own bars."""
    from ..data.daily import R11_END, R11_START, load_daily_r11
    from .universe_sp500 import membership_intervals, tickers_between

    spy = naive(load_daily_r11("SPY", "all"))
    check_no_holdout([spy.index[-1].date()])

    def member(sym, sessions):
        d = np.asarray(sessions.date)
        return np.any([(d >= a) & (d < b) for a, b in membership_intervals(sym)], axis=0)

    bars = {s: naive(load_daily_r11(s, "all")) for s in tickers_between(R11_START, R11_END)}
    P = build_panel(bars, spy.index, member)
    ends = {(n.split("@")[0], str(P.days[i].date())) for n, i, e in zip(P.names, P.last, P.ended) if e == 2}
    if {s for s, _ in ends} != {s for s, _ in X.FAILED} - {"EXE"}:  # EXE's old run was never a member under that ticker
        raise RuntimeError(f"failure list does not match the data: {sorted(ends)}")
    return P, spy


# ------------------------------------------------------------------------------------------------
# the stock account
# ------------------------------------------------------------------------------------------------
def candidates(P: Panel, entry: str, draw: int = 0, member: np.ndarray | None = None, shuffle: bool = False) -> list[np.ndarray]:
    """Ranked instruments to buy after each session's close. `shuffle`: dips in random order (exp_r13 amendment 1)."""
    m = (P.member if member is None else member) & np.isfinite(P.c) & np.isfinite(P.ind["atr14"])
    if entry == "dip":
        ok = m & (P.c > P.ind["sma200"] * TIE) & (P.ind["rsi2"] < 10)
        rank = np.random.default_rng(draw).random(P.c.shape) if shuffle else P.ind["rsi2"]
    else:
        ok = m & (P.c > P.ind["hh"]) if entry == "breakout" else m
        rank = np.random.default_rng(draw).random(P.c.shape)
    out = []
    for d in range(len(ok)):
        k = np.flatnonzero(ok[d])
        out.append(k[np.argsort(rank[d, k], kind="stable")])
    return out


@dataclass
class Position:
    k: int
    shares: float
    paid: float
    stop: float
    day: int
    n: int = 0
    peak: float = 0.0
    value: float = 0.0  # last close
    armed: int = -1  # session of the first exit signal
    sell: str = ""  # pending order: "" | market | limit


def simulate(P: Panel, entry: str, exit_: str, cost: float = X.COST_STOCK, draw: int = 0, member: np.ndarray | None = None,
             rate: np.ndarray | None = None, slots: int = X.SLOTS, shuffle: bool = False) -> tuple[np.ndarray, pd.DataFrame, np.ndarray]:
    """Account value at each close, the trades, and the share of the account held in losers past their exit signal."""
    cand, D = candidates(P, entry, draw, member, shuffle), len(P.days)
    atr, sma5 = P.ind["atr14"], P.ind["sma5"]
    cash, pos, trades = X.CASH, [], []
    eq, stuck = np.full(D, X.CASH), np.zeros(D)

    def close(p: Position, d: int, px: float, why: str) -> None:
        nonlocal cash
        cash += p.shares * px
        trades.append((P.names[p.k], p.day, d, p.paid, px, why, p.armed, p.shares * p.paid))

    for d in range(X.FIRST, D):
        if rate is not None:
            cash *= 1 + rate[d]
        held, keep = {p.k for p in pos}, []
        for p in pos:
            px = P.o[d, p.k] * (1 - cost)
            if p.sell and np.isfinite(px) and (p.sell == "market" or px >= p.paid):
                close(p, d, px, "signal" if p.n < X.GIVE_UP or p.sell == "limit" else "gave up")
            else:
                keep.append(p)
        pos = keep
        for k in cand[d - 1]:
            if len(pos) >= slots:
                break
            o = P.o[d, k]
            stop = P.c[d - 1, k] - X.STOP_ATR[entry] * atr[d - 1, k]
            if k in held or not np.isfinite(o) or o <= stop:
                continue
            spend = min(eq[d - 1] / slots, cash)
            if spend < 1e-6:
                break
            cash -= spend
            pos.append(Position(int(k), spend / (o * (1 + cost)), o * (1 + cost), stop, d, value=o))
        keep = []
        for p in pos:
            c = P.c[d, p.k]
            if np.isfinite(c):
                if exit_ == "normal" and P.lo[d, p.k] <= p.stop:
                    close(p, d, min(P.o[d, p.k], p.stop) * (1 - cost), "stop")
                    continue
                p.value, p.n, p.peak = c, p.n + 1, max(p.peak, c)
                if entry == "dip":
                    sig = c > sma5[d, p.k] * TIE
                elif entry == "breakout":
                    sig = c < p.peak - 3 * atr[d, p.k]
                else:
                    sig = False
                sig = sig or p.n >= X.MAX_HOLD[entry]
                if sig and p.armed < 0:
                    p.armed = d
                if exit_ in ("normal", "nostop"):
                    p.sell = "market" if sig or p.sell else ""
                elif exit_ == "giveup" and p.n >= X.GIVE_UP:
                    p.sell = "market"
                else:
                    p.sell = "limit" if p.armed >= 0 and c * (1 - cost) > p.paid else ""
            if d == P.last[p.k] and P.ended[p.k]:
                close(p, d, p.value if P.ended[p.k] == 1 else 0.0, "merged" if P.ended[p.k] == 1 else "failed")
                continue
            keep.append(p)
        pos = keep
        eq[d] = cash + sum(p.shares * p.value for p in pos)
        stuck[d] = sum(p.shares * p.value for p in pos if p.armed >= 0 and p.value < p.paid) / eq[d]
    for p in pos:
        close(p, D - 1, p.value, "still held")
    t = pd.DataFrame(trades, columns=["name", "buy", "sell", "paid", "got", "why", "armed", "size"])
    return eq, t.assign(ret=t["got"] / t["paid"] - 1), stuck


# ------------------------------------------------------------------------------------------------
# QQQ
# ------------------------------------------------------------------------------------------------
def qqq_minutes(daily_all: pd.DataFrame) -> dict:
    """R12's minute matrices in dividend-adjusted prices, plus the 14-day typical move."""
    a = load_index("QQQ")
    return adjust_minutes(a, daily_all["close"])


def adjust_minutes(a: dict, close_all: pd.Series) -> dict:
    cl = pd.DataFrame(a["close"]).ffill(axis=1).to_numpy()
    f = close_all.reindex(pd.DatetimeIndex(a["days"])).to_numpy() / cl[:, -1]
    if not np.isfinite(f).all():
        raise RuntimeError("QQQ daily and minute sessions differ")
    return {"raw": a, "days": pd.DatetimeIndex(a["days"]), "typ": frame(a)["vol14"], "cl": cl * f[:, None],
            **{k: a[k] * f[:, None] for k in ("open", "high", "low")}, "f": f}


def momentum(q: dict, exit_: str, offset: int, cost: float = X.COST_QQQ, cash_day: np.ndarray | None = None) -> tuple[np.ndarray, pd.DataFrame]:
    """One account trading R12's 1% momentum signals. Returns daily growth factors and the trades."""
    t = noise_trades(q["raw"], start=30 + offset)
    t = t[t["move"] > X.MOVE]
    di = q["days"].get_indexer(pd.DatetimeIndex(t["day"]))
    n, M = q["cl"].shape
    val, eq, rows = 1.0, np.ones(n), []
    free = (0, 0)  # first (session, minute) at which the account is flat
    held: list[tuple[int, int, float, float]] = []  # carried stretches: (from session, to session, units, value if sold)
    for d, r in zip(di, t.itertuples()):
        if d < X.FIRST or (d, r.em) < free or (cash_day is not None and not cash_day[d]):
            continue
        f, em, xm = q["f"][d], int(r.em), int(r.xm)
        ep, xp, end = r.ep * f, r.xp * f, (d, xm)
        why = "signal"
        if exit_ == "normal" and np.isfinite(q["typ"][d]):
            stop = ep * (1 - r.side * q["typ"][d])
            bad = q["low"][d, em:xm] <= stop if r.side > 0 else q["high"][d, em:xm] >= stop
            if bad.any():
                m = em + int(np.argmax(bad))
                xp = min(q["open"][d, m], stop) if r.side > 0 else max(q["open"][d, m], stop)
                end, why = (d, m), "stop"
        paid = ep * (1 + cost)
        if exit_ in ("never", "giveup") and r.side > 0 and xp * (1 - cost) < paid:
            level = paid / (1 - cost)
            units = val / paid
            done = None
            for e in range(d, n):
                if exit_ == "giveup" and e - d >= X.GIVE_UP:
                    k = int(np.flatnonzero(np.isfinite(q["open"][e]))[0])
                    done = (e, k, q["open"][e, k], "gave up")
                    break
                a = xm if e == d else 0
                hit = q["high"][e, a:] >= level
                if hit.any():
                    m = a + int(np.argmax(hit))
                    done = (e, m, max(q["open"][e, m], level), "recovered")
                    break
            last = n if done is None else done[0]
            held.append((d, last, units))
            got = q["cl"][-1, -1] if done is None else done[2] * (1 - cost)
            val = units * got
            rows.append((d, last if done else n - 1, 1, got / paid - 1, "still held" if done is None else done[3]))
            free = (n, 0) if done is None else (done[0], done[1] + 1)
            eq[last:] = val
            continue
        ret = xp * (1 - cost) / paid - 1 if r.side > 0 else (ep * (1 - cost) - xp * (1 + cost)) / ep
        val *= 1 + ret
        eq[d:] = val
        free = (end[0], end[1])
        rows.append((d, d, r.side, ret, why))
    for d, last, units in held:
        eq[d:last] = units * q["cl"][d:last, -1]
    return eq, pd.DataFrame(rows, columns=["buy", "sell", "side", "ret", "why"])


def switch(o: np.ndarray, c: np.ndarray, want: np.ndarray, cost: float) -> np.ndarray:
    """Whole account in or out. `want[d]`: decided at the close of d, filled at the open of d+1. Returns account value from 1."""
    eq, val, inside = np.ones(len(c)), 1.0, False
    for d in range(X.FIRST, len(c)):
        go = bool(want[d - 1])
        if inside:
            val *= o[d] / c[d - 1]
        if go != inside:
            val *= (1 - cost) if inside else 1 / (1 + cost)
            inside = go
        if inside:
            val *= c[d] / o[d]
        eq[d] = val
    return eq


def dip_hold(o: np.ndarray, c: np.ndarray, x: pd.DataFrame, cost: float) -> tuple[np.ndarray, pd.DataFrame]:
    """Buy an index dip with the whole account and never sell at a loss."""
    n = len(c)
    P = Panel(pd.RangeIndex(n), ["index"], o[:, None], o[:, None], o[:, None], c[:, None], np.ones((n, 1), bool), np.array([n - 1]), np.array([0]),
              {k: x[k].to_numpy()[:, None] for k in ("sma5", "sma200", "rsi2", "atr14")} | {"hh": np.full((n, 1), np.nan)})
    eq, t, _ = simulate(P, "dip", "never", cost, slots=1)
    return eq / X.CASH, t


# ------------------------------------------------------------------------------------------------
# measures
# ------------------------------------------------------------------------------------------------
def to_returns(eq: np.ndarray) -> np.ndarray:
    return np.r_[0.0, eq[1:] / eq[:-1] - 1]


def drawdown(eq: np.ndarray) -> float:
    return float((eq / np.maximum.accumulate(eq) - 1).min())


def period_return(r: np.ndarray, days: pd.DatetimeIndex, a, b) -> float:
    m = (days >= pd.Timestamp(a)) & (days <= pd.Timestamp(b))
    return float(np.prod(1 + r[m]) - 1)


def lead_ci(r: np.ndarray, bench: np.ndarray, days: pd.DatetimeIndex, first="2022-01-01", n: int = 2000) -> tuple[float, float, float]:
    """Mean lead in % a year since `first`, with a 95% interval from resampling months."""
    m = days >= pd.Timestamp(first)
    mon = days[m].year * 12 + days[m].month
    x = pd.Series(r[m] - bench[m]).groupby(np.asarray(mon)).agg(["sum", "size"]).to_numpy()
    k = np.random.default_rng(0).integers(0, len(x), (n, len(x)))
    lo, hi = np.percentile(x[k, 0].sum(1) / x[k, 1].sum(1), [2.5, 97.5])
    return tuple(float(v * 252 * 100) for v in (x[:, 0].sum() / x[:, 1].sum(), lo, hi))


@dataclass
class Result:
    name: str
    r: np.ndarray  # daily returns on the SPY calendar
    trades: pd.DataFrame
    draws: int = 1
    stuck: float = 0.0
    draw_dd: float = 0.0
    finals: tuple[float, ...] = ()  # each account's final value

    def drop(self) -> float:
        """Worst drop of a single account (the average over the draws)."""
        return self.draw_dd if self.draws > 1 else drawdown(np.cumprod(1 + self.r))

    def stats(self) -> dict:
        t = self.trades
        done = t[t["why"] != "still held"] if len(t) else t
        left = t[(t["why"] == "still held") & (t["ret"] < 0) & (t["armed"] >= 0)] if "armed" in t else t[(t["why"] == "still held") & (t["ret"] < 0)]
        return {"trades": len(t) / self.draws, "win": float((done["ret"] > 0).mean()) if len(done) else float("nan"),
                "worst": float(t["ret"].min()) if len(t) else float("nan"), "longest": int((t["sell"] - t["buy"]).max()) if len(t) else 0,
                "left": len(left) / self.draws, "failed": float((t["why"] == "failed").sum() / self.draws) if len(t) else 0.0}


def _stock_job(args) -> tuple[str, np.ndarray, pd.DataFrame, float, float]:
    P, entry, exit_, cost, draw, member, rate, shuffle = args
    eq, t, stuck = simulate(P, entry, exit_, cost, draw, member, rate, shuffle=shuffle)
    return f"{entry}/{exit_}", to_returns(eq), t, float(stuck[X.FIRST:].mean()), drawdown(eq)


_SHARED: dict = {}


def _init(shared: dict) -> None:
    _SHARED.update(shared)


def _run_shared(args) -> tuple:
    entry, exit_, cost, draw, kind = args
    P = _SHARED["P"]
    member = np.broadcast_to(P.member[-1], P.member.shape) if kind == "today" else None
    return (kind, cost, *_stock_job((P, entry, exit_, cost, draw, member, _SHARED["rate"] if kind == "tbill" else None, kind == "shuffled")))


def tbill(days: pd.DatetimeIndex) -> np.ndarray:
    """Daily interest for each session, from the last published rate before it."""
    s = pd.read_csv(get_settings().cache_dir / INDEX_DIR / "DTB3.csv", index_col=0, parse_dates=True).iloc[:, 0].dropna()
    check_no_holdout([s.index[-1].date()])
    return (s.reindex(days, method="ffill").shift(1).fillna(0) / 100 / 252).to_numpy()


def run_all(progress=print, workers: int = 5, log: bool = True) -> tuple[str, dict]:
    P, spy = load_panel()
    days = P.days
    progress(f"{len(days)} sessions, {len(P.names)} instruments, {int((P.ended == 2).sum())} failures, {int((P.ended == 1).sum())} mergers")
    jobs = []
    for kind, cost in (("main", X.COST_STOCK), ("double", 2 * X.COST_STOCK), ("today", X.COST_STOCK), ("tbill", X.COST_STOCK)):
        jobs += [(e, x, cost, s, kind) for e in X.ENTRIES for x in X.EXITS for s in range(1 if e == "dip" else X.DRAWS)]
    jobs += [("dip", x, X.COST_STOCK, s, "shuffled") for x in X.EXITS for s in range(X.DRAWS)]
    res: dict[tuple[str, str], Result] = {}
    parts: dict[tuple[str, str], list] = {}
    with ProcessPoolExecutor(workers, initializer=_init, initargs=({"P": P, "rate": tbill(days)},)) as pool:
        qjob = pool.submit(qqq_part, days)
        for kind, _, name, r, t, stuck, dd in pool.map(_run_shared, jobs, chunksize=4):
            parts.setdefault((kind, name), []).append((r, t, stuck, dd))
        for key, z in parts.items():
            res[key] = Result(key[1], np.mean([r for r, *_ in z], 0), pd.concat([t for _, t, *_ in z], ignore_index=True), len(z),
                              float(np.mean([s for *_, s, _ in z])), float(np.mean([dd for *_, dd in z])),
                              tuple(float(X.CASH * np.prod(1 + r)) for r, *_ in z))
        progress("stock accounts done")
        res.update(qjob.result())
    r = to_returns(switch(spy["open"].to_numpy(), spy["close"].to_numpy(), np.ones(len(days), bool), X.COST_QQQ))
    for kind in ("main", "double"):
        res[(kind, "hold-SPY")] = Result("hold-SPY", r, pd.DataFrame(columns=["ret", "why", "buy", "sell"]))
    progress("QQQ and index accounts done")
    crash = crash_test()
    md = report(res, days, crash)
    if log:
        progress(f"{write_log(res, days)} rows added to {LOG_FILE.name}")
    return md, {"res": res, "days": days, "P": P, "crash": crash}


def qqq_part(days: pd.DatetimeIndex) -> dict:
    d = naive(pd.read_parquet(get_settings().cache_dir / INDEX_DIR / "QQQ.parquet"))
    check_no_holdout([d.index[-1].date()])
    if not d.index.equals(days):
        raise RuntimeError("QQQ and SPY sessions differ")
    q = qqq_minutes(d)
    x = prepare_daily(d)
    o, c = d["open"].to_numpy(), d["close"].to_numpy()
    up = (x["close"] > x["sma200"] * TIE).to_numpy()
    at = days.get_indexer(q["days"])
    empty = pd.DataFrame(columns=["ret", "why", "buy", "sell"])

    def on_days(eq):
        return to_returns(pd.Series(eq, at).reindex(range(len(days))).ffill().fillna(1.0).to_numpy())

    out = {}
    for kind, cost in (("main", X.COST_QQQ), ("double", 2 * X.COST_QQQ)):
        for e in X.EXITS:
            z = [momentum(q, e, k, cost) for k in OFFSETS]
            out[(kind, f"momentum/{e}")] = Result(f"momentum/{e}", np.mean([on_days(v) for v, _ in z], 0), pd.concat([t for _, t in z]), len(OFFSETS),
                                                  0.0, float(np.mean([drawdown(v) for v, _ in z])))
        out[(kind, "hold-QQQ")] = Result("hold-QQQ", to_returns(switch(o, c, np.ones(len(c), bool), cost)), empty)
        tr = to_returns(switch(o, c, up, cost))
        out[(kind, "trend")] = Result("trend", tr, empty)
        cash = np.r_[False, ~up[:-1]] & np.r_[False, False, ~up[:-2]]  # out at yesterday's close and staying out at today's open
        z = [momentum(q, "nostop", k, cost, cash[at]) for k in OFFSETS]
        m = np.mean([on_days(v) for v, _ in z], 0)
        out[(kind, "trend+momentum")] = Result(
            "trend+momentum", (1 + tr) * (1 + m) - 1, pd.concat([t for _, t in z]), len(OFFSETS), 0.0,
            float(np.mean([drawdown(np.cumprod((1 + tr) * (1 + on_days(v)))) for v, _ in z])))
        eq, t = dip_hold(o, c, x, cost)
        out[(kind, "dip-hold")] = Result("dip-hold", to_returns(eq), t)
    return out


def crash_test() -> dict:
    s = pd.read_csv(get_settings().cache_dir / INDEX_DIR / "NASDAQ100.csv", index_col=0, parse_dates=True).iloc[:, 0].dropna()
    check_no_holdout([s.index[-1].date()])
    x = prepare_daily(pd.DataFrame({k: s for k in ("open", "high", "low", "close")}))
    c = s.to_numpy()
    up = (x["close"] > x["sma200"] * TIE).to_numpy()
    # a decision at the close of d fills at the close of d+1: use tomorrow's close as tomorrow's "open"
    eq = {"hold": switch(c, c, np.ones(len(c), bool), X.COST_QQQ), "trend": switch(c, c, up, X.COST_QQQ)}
    eq["dip-hold"], t = dip_hold(c, c, x, X.COST_QQQ)
    return {"days": s.index, "eq": eq, "trades": t}


# ------------------------------------------------------------------------------------------------
# report
# ------------------------------------------------------------------------------------------------
STOCK = [f"{e}/{x}" for e in X.ENTRIES for x in X.EXITS]
MOM = [f"momentum/{x}" for x in X.EXITS]
WHOLE = ["hold-SPY", "hold-QQQ", "trend", "trend+momentum", "dip-hold"]


def verdict(res: dict, name: str, days: pd.DatetimeIndex) -> dict:
    later = ("2022-23", "2024-26")

    def ret(kind, n, p):
        return period_return(res[(kind, n)].r, days, *X.PERIODS[p])

    rivals = ["hold-SPY"]
    if "/" in name:
        e, x = name.split("/")
        rivals += [f"{e}/normal"] * (x != "normal") + [f"random/{x}"] * (e in ("dip", "breakout"))
    else:
        rivals += ["hold-QQQ"]
    beats = {k: {n: all(ret(k, name, p) > ret(k, n, p) for p in later) for n in rivals} for k in ("main", "double")}
    lead = lead_ci(res[("main", name)].r, res[("main", "hold-SPY")].r, days)
    dd = res[("main", name)].drop(), res[("main", "hold-SPY")].drop()
    ok = all(beats["main"].values()) and all(beats["double"].values()) and lead[1] > 0 and dd[0] >= dd[1]
    return {"pass": ok, "lead": lead, "beats": beats, "dd": dd}


def report(res: dict, days: pd.DatetimeIndex, crash: dict) -> str:
    def growth(r):
        return X.CASH * np.cumprod(1 + r)

    head = "| Rule | $10,000 became | " + " | ".join(X.PERIODS) + " | Worst drop | Trades | Win rate | Worst trade | Longest hold (sessions) | Money stuck | Failed | Still stuck at the end |"
    md = ["### Every rule, after costs", "", head, "|---|" + "---|" * (head.count("|") - 2)]
    for n in [*WHOLE, *STOCK, *MOM]:
        x = res[("main", n)]
        g, s = growth(x.r), x.stats()
        per = " | ".join(f"{period_return(x.r, days, *p):+.0%}" for p in X.PERIODS.values())
        extra = f"{s['trades']:.0f} | {s['win']:.0%} | {s['worst']:.0%} | {s['longest']} | {x.stuck:.0%} | {s['failed']:.1f} | {s['left']:.1f}" if len(x.trades) else " | ".join([""] * 7)
        md.append(f"| {n} | {g[-1]:,.0f} | {per} | {x.drop():.0%} | {extra} |")
    md += ["", "### Verdict (lead over SPY in % a year since 2022)", "", "| Rule | Lead [95%] | Beats in both later periods | At double costs | Worst drop vs SPY | Pass |",
           "|---|---|---|---|---|---|"]
    V = {}
    for n in [*WHOLE[2:], *STOCK, *MOM]:
        V[n] = v = verdict(res, n, days)

        def names(b):
            return ", ".join(f"{k}: {'yes' if ok else 'no'}" for k, ok in b.items())

        md.append(f"| {n} | {v['lead'][0]:+.1f} [{v['lead'][1]:+.1f}, {v['lead'][2]:+.1f}] | {names(v['beats']['main'])} | {names(v['beats']['double'])} | "
                  f"{v['dd'][0]:.0%} vs {v['dd'][1]:.0%} | {'**PASS**' if v['pass'] else 'no'} |")
    md += ["", "### Checks (what $10,000 became)", "", "| Rule | Main | Double costs | Only today's members | Cash earns T-bills |", "|---|---|---|---|---|"]
    for n in STOCK:
        md.append(f"| {n} | " + " | ".join(f"{growth(res[(k, n)].r)[-1]:,.0f}" for k in ("main", "double", "today", "tbill")) + " |")
    md += ["", "### Dip buying with the dips taken in random order (20 accounts, amendment 1)", "",
           "| Exit | $10,000 became, average | Lowest and highest account | " + " | ".join(X.PERIODS) + " |", "|---|---|---|" + "---|" * len(X.PERIODS)]
    for e in X.EXITS:
        x = res[("shuffled", f"dip/{e}")]
        md.append(f"| {e} | {growth(x.r)[-1]:,.0f} | {min(x.finals):,.0f} to {max(x.finals):,.0f} | "
                  + " | ".join(f"{period_return(x.r, days, *p):+.0%}" for p in X.PERIODS.values()) + " |")
    yrs = sorted(set(days.year))
    show = ["hold-SPY", "hold-QQQ", "trend", "trend+momentum", "dip-hold", "dip/normal", "dip/never", "random/normal", "random/never", "momentum/nostop", "momentum/never"]
    md += ["", "### Year by year", "", "| Year | " + " | ".join(show) + " |", "|---|" + "---|" * len(show)]
    for y in yrs:
        md.append(f"| {y} | " + " | ".join(f"{np.prod(1 + res[('main', n)].r[days.year == y]) - 1:+.0%}" for n in show) + " |")
    d = crash["days"]
    md += ["", f"### Crash test: Nasdaq-100 index, {d[X.FIRST].date()} to {d[-1].date()}, no dividends", "",
           "| Rule | $10,000 became | Worst drop | Longest time below an earlier high (years) | 2000-2002 | 2008 |", "|---|---|---|---|---|---|"]
    for n, e in crash["eq"].items():
        peak = np.maximum.accumulate(e)
        top = pd.Series(np.where(e >= peak, np.arange(len(e)), np.nan)).ffill().to_numpy().astype(int)
        long = max((d[i] - d[j]).days for i, j in enumerate(top)) / 365.25
        r = to_returns(e)
        md.append(f"| {n} | {X.CASH * e[-1]:,.0f} | {drawdown(e):.0%} | {long:.1f} | {period_return(r, d, '2000-01-01', '2002-12-31'):+.0%} | "
                  f"{period_return(r, d, '2008-01-01', '2008-12-31'):+.0%} |")
    t = crash["trades"]
    k = (t["sell"] - t["buy"]).idxmax()
    md += ["", f"dip-hold: {len(t)} trades, {(t['ret'] > 0).mean():.0%} won. Longest hold: bought {d[t.at[k, 'buy']].date()}, sold {d[t.at[k, 'sell']].date()} "
               f"({(d[t.at[k, 'sell']] - d[t.at[k, 'buy']]).days / 365.25:.1f} years).", ""]
    return "\n".join(md)


def write_log(res: dict, days: pd.DatetimeIndex) -> int:
    """One row per configuration and period in the shared columns. Units: the period's total return, not R."""
    now, rev, n = datetime.now().isoformat(timespec="seconds"), _git_sha(), 0
    with LOG_FILE.open("a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\r\n")
        for (kind, name), x in res.items():
            for p, (a, b) in X.PERIODS.items():
                ret, spy = (period_return(v.r, days, a, b) for v in (x, res[("main", "hold-SPY")]))
                k = int(round(x.stats()["trades"]))
                w.writerow([now, rev, f"r13-{name}-{kind}", f"{a}..{b}", False, k, k, "nan", "nan", "nan", round(ret, 4), "nan", "nan", round(spy, 4),
                            round(ret - spy, 4), "nan", "nan", "",
                            f"R13 {name}, {kind} run (units: total return over the period, not R; baseline = SPY; trades = whole sample)"])
                n += 1
    return n


