"""R8 (issue #72): point-in-time S&P 500, 2016-2023 minute archive, per-sector models and
stock-behaviour features. Hypotheses and verdict rules: research/exp_r8.py (pre-registered).

This module is the plumbing:
- `FastLabeler`: numpy re-implementation of labeling.label_setup, backtest.simulate_fill and
  baseline.random_baseline (identical results, tested), ~50x faster, so 800k setups fit in hours.
- `build_symbol`: one symbol over a period -> setup rows (H1-H3: ORB + VWAP with the R1 cost-floor
  stops, features, behaviour features, net labels, random baseline) and H4 grid rows (ORB cells).
  Only setups on days the symbol was an index member are kept.
- `build`: all symbols, 2 processes, one parquet per symbol (resumable).
- analysis helpers: bps, regimes, Bonferroni bar, the discovery->check model protocol.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass, replace
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from ..costs import DEFAULT_COST, CostModel
from ..ml.dataset import DATASET_DIR
from ..strategies import OpeningRangeBreakout, VWAPReversion
from ..strategies.base import Setup
from ..strategies.orb import ORBParams
from ..strategies.stops import StopParams, WiderStops

DISCOVERY = (date(2016, 1, 4), date(2021, 12, 31))
CHECK = (date(2022, 1, 3), date(2023, 12, 29))
CONFIRM = (date(2024, 1, 2), date(2026, 9, 30))  # the existing dev period
HOLDOUT_START = date(2026, 10, 1)  # never loaded
FLOOR = 0.05  # R1 cost floor: stopped round trip <= 0.05R
OUT_DIR = DATASET_DIR / "r8"
WARMUP_CAL_DAYS = 200  # >= 120 sessions of history for behaviour features
BEHAVIOUR_DAYS = 120
GRID_OR = (5, 15, 30)
GRID_RVOL = (1.2, 1.5, 2.0)
GRID_RR = (1.5, 2.0, 3.0)
BEHAVIOUR_FEATURES = ["b_orb_ft", "b_range_med", "b_beta", "b_gap_fill", "b_own_netr"]


def h1_strategies():
    return [
        WiderStops(OpeningRangeBreakout(), StopParams(max_cost_r=FLOOR, target="scale")),
        WiderStops(VWAPReversion(), StopParams(max_cost_r=FLOOR, target="keep")),
    ]


# ---------------------------------------------------------------------------------------------
# Fast labels (same conventions as labeling.label_setup / backtest.simulate_fill)
# ---------------------------------------------------------------------------------------------
class FastLabeler:
    def __init__(self, df: pd.DataFrame, max_bars: int = 120, exit_minutes_before_close: int = 5) -> None:
        self.index = df.index
        self.o = df["open"].to_numpy(float)
        self.h = df["high"].to_numpy(float)
        self.l = df["low"].to_numpy(float)
        self.c = df["close"].to_numpy(float)
        self.mtc = df["minutes_to_close"].to_numpy(float) if "minutes_to_close" in df else None
        self.atr_pct = df["atr_pct"].to_numpy(float) if "atr_pct" in df else None
        days = df.index.normalize()
        self.day = days.asi8
        self.max_bars = max_bars
        self.exit_mtc = exit_minutes_before_close
        self.pos = pd.Series(np.arange(len(df)), index=df.index)

    def _window_end(self, i: int) -> int:
        """Exclusive end of the bars label_setup walks from i+1 (same day, mtc > exit_mtc)."""
        n = len(self.o)
        hi = min(n, i + 1 + self.max_bars)
        if hi <= i + 1:
            return i + 1
        seg_day = self.day[i + 1:hi] != self.day[i]
        bad = seg_day.copy()
        if self.mtc is not None:
            bad |= self.mtc[i + 1:hi] <= self.exit_mtc
        k = np.flatnonzero(bad)
        return i + 1 + (int(k[0]) if len(k) else hi - i - 1)

    def label(self, i: int, long: bool, entry: float, stop: float, target: float):
        """(outcome, exit_price, j) or None, exactly as label_setup."""
        end = self._window_end(i)
        if end <= i + 1:
            return None
        o, h, l = self.o[i + 1:end], self.h[i + 1:end], self.l[i + 1:end]
        if long:
            so, to, sl, th = o <= stop, o >= target, l <= stop, h >= target
        else:
            so, to, sl, th = o >= stop, o <= target, h >= stop, l <= target
        anyhit = so | to | sl | th
        k = np.flatnonzero(anyhit)
        if len(k):
            k = int(k[0])
            j = i + 1 + k
            if so[k]:
                return "stop", float(o[k]), j
            if to[k]:
                return "target", float(o[k]), j
            if sl[k]:
                return "stop", float(stop), j
            return "target", float(target), j
        j = end - 1
        return "time", float(self.c[j]), j

    def gross_r(self, i: int, s: Setup):
        long = s.side == "long"
        if s.risk_per_share <= 0:
            return None
        lab = self.label(i, long, s.entry, s.stop, s.target)
        if lab is None:
            return None
        sign = 1.0 if long else -1.0
        return lab[0], (lab[1] - s.entry) * sign / s.risk_per_share, lab[2] - i

    def fill(self, i: int, side: str, stop: float, target: float, slip_bps: float):
        """simulate_fill: (outcome, entry_px, exit_px) or a skip reason string."""
        if i + 1 >= len(self.o) or self.day[i + 1] != self.day[i]:
            return "no_next_bar"
        long = side == "long"
        slip = slip_bps / 1e4
        raw = self.o[i + 1]
        fill = raw * (1 + slip) if long else raw * (1 - slip)
        for px in (raw, fill):
            if (long and (px <= stop or px >= target)) or (not long and (px >= stop or px <= target)):
                return "gapped"
        if abs(fill - stop) <= 0:
            return "no_exit_window"
        lab = self.label(i, long, fill, stop, target)
        if lab is None:
            return "no_exit_window"
        out, px, _ = lab
        if out in ("stop", "time"):
            px = px * (1 - slip) if long else px * (1 + slip)
        return out, fill, px

    def net_r(self, i: int, s: Setup, cost: CostModel):
        bps = cost.slippage_bps(s.features.get("atr_pct"))
        f = self.fill(i, s.side, s.stop, s.target, bps)
        if isinstance(f, str):
            return np.nan, None, f, bps
        out, e, x = f
        sign = 1.0 if s.side == "long" else -1.0
        return (x - e) * sign / s.risk_per_share, out, None, bps

    def baseline(self, i: int, s: Setup, cost: CostModel, rng: np.random.Generator, draws: int = 3,
                 min_minutes_to_close: int = 30) -> float:
        """random_baseline: mean net R of `draws` random same-day entries at/after the signal."""
        j_end = i
        n = len(self.o)
        while j_end + 1 < n and self.day[j_end + 1] == self.day[i] and self.mtc[j_end + 1] >= min_minutes_to_close:
            j_end += 1
        cand = np.arange(i, j_end + 1)
        risk_frac = s.risk_per_share / s.entry
        sign = 1.0 if s.side == "long" else -1.0
        rr = s.reward_risk
        out = []
        for j in rng.choice(cand, size=draws, replace=True):
            e = float(self.c[j])
            risk = risk_frac * e
            stop, target = e - sign * risk, e + sign * risk * rr
            bps = cost.slippage_bps(None if self.atr_pct is None else float(self.atr_pct[j]))
            f = self.fill(int(j), s.side, stop, target, bps)
            if isinstance(f, str):
                continue
            _, fe, fx = f
            out.append((fx - fe) * sign / risk)
        return float(np.mean(out)) if out else float("nan")


# ---------------------------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------------------------
def _check_end(end: date) -> None:
    if end >= HOLDOUT_START:
        raise ValueError("R8 never loads the holdout (2026-10-01 onward)")


def load_bars(sym: str, start: date, end: date) -> tuple[pd.DataFrame, dict]:
    """Minute bars + session closes. Archive for days <= 2023-12-29, the dev cache after."""
    from ..data.calendar import session_closes
    from ..data.historical import ARCHIVE_END, archive_session_closes, get_bars, get_bars_archive

    _check_end(end)
    frames, closes = [], {}
    if start <= ARCHIVE_END:
        e = min(end, ARCHIVE_END)
        frames.append(get_bars_archive(sym, start, e))
        closes.update(archive_session_closes(start, e))
    if end > ARCHIVE_END:
        s = max(start, ARCHIVE_END + timedelta(days=1))
        frames.append(get_bars(sym, s, end))
        closes.update(session_closes(s, end))
    frames = [f for f in frames if not f.empty]
    df = pd.concat(frames).sort_index() if frames else pd.DataFrame()
    return df, closes


_MARKET: dict = {}


def market_context(start: date, end: date):
    """(market_frame for setup features, SPY daily frame) for the period, cached per process."""
    from ..indicators import prepare
    from ..ml.features import add_context_columns, market_frame

    key = (start, end)
    if key not in _MARKET:
        spy, closes = load_bars("SPY", start - timedelta(days=WARMUP_CAL_DAYS), end)
        p = add_context_columns(prepare(spy, closes=closes))
        _MARKET.clear()
        _MARKET[key] = (market_frame(p), daily_from_minutes(spy))
    return _MARKET[key]


def daily_from_minutes(df: pd.DataFrame) -> pd.DataFrame:
    d = df.index.date
    g = df.groupby(d)
    out = pd.DataFrame({"open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(),
                        "close": g["close"].last(), "volume": g["volume"].sum()})
    out.index = pd.Index(out.index, name="day")
    return out


# ---------------------------------------------------------------------------------------------
# Behaviour features (H3): per stock, per day, from that stock's own PRIOR sessions only
# ---------------------------------------------------------------------------------------------
def orb_follow_through(df: pd.DataFrame, or_minutes: int = 15, last_minute: int = 120) -> pd.Series:
    """Per session: 1 if the first close beyond the opening range (either side, minutes
    or_minutes..last_minute, no other filters) was still beyond that level at the session's last
    bar, 0 if not, NaN without a breakout. Needs or_high/or_low/minutes_since_open (prepare)."""
    d = df.index.date
    m = df["minutes_since_open"].to_numpy()
    c = df["close"].to_numpy()
    hi, lo = df["or_high"].to_numpy(), df["or_low"].to_numpy()
    win = (m >= or_minutes) & (m <= last_minute) & ~np.isnan(hi)
    up = win & (c > hi)
    dn = win & (c < lo)
    ev = pd.DataFrame({"d": d, "up": up, "dn": dn, "hi": hi, "lo": lo, "c": c})
    last_close = ev.groupby("d")["c"].last()
    first = ev[ev["up"] | ev["dn"]].groupby("d").first()
    ft = pd.Series(np.nan, index=last_close.index)
    lc = last_close.reindex(first.index)
    ft.loc[first.index] = np.where(first["up"], lc > first["hi"], lc < first["lo"]).astype(float)
    return ft


def behaviour_daily(df: pd.DataFrame, spy_daily: pd.DataFrame, n: int = BEHAVIOUR_DAYS) -> pd.DataFrame:
    """b_* features indexed by session date. The value on day t uses sessions before t only."""
    daily = daily_from_minutes(df)
    prev_close = daily["close"].shift(1)
    rng_pct = (daily["high"] - daily["low"]) / daily["open"] * 100
    ret = daily["close"] / prev_close - 1
    spy_c = spy_daily["close"].reindex(daily.index)
    mret = spy_c / spy_c.shift(1) - 1
    gap = daily["open"] / prev_close - 1
    gap_day = (gap.abs() >= 0.005).astype(float)
    filled = (((gap > 0) & (daily["low"] <= prev_close)) | ((gap < 0) & (daily["high"] >= prev_close))).astype(float)
    ft = orb_follow_through(df).reindex(daily.index)
    mp, mg, mo = n // 2, max(5, n // 12), n // 6  # 60 / 10 / 20 for n = 120
    out = pd.DataFrame(index=daily.index)
    out["b_range_med"] = rng_pct.rolling(n, min_periods=mp).median().shift(1)
    cov = ret.rolling(n, min_periods=mp).cov(mret)
    out["b_beta"] = (cov / mret.rolling(n, min_periods=mp).var()).shift(1)
    gd = gap_day.rolling(n, min_periods=1).sum()
    gf = (filled * gap_day).rolling(n, min_periods=1).sum()
    out["b_gap_fill"] = (gf / gd).where(gd >= mg).shift(1)
    cnt = ft.notna().astype(float).rolling(n, min_periods=1).sum()
    hits = ft.fillna(0).rolling(n, min_periods=1).sum()
    out["b_orb_ft"] = (hits / cnt).where(cnt >= mo).shift(1)
    return out


def own_netr(ds: pd.DataFrame, window: str = "250D", min_n: int = 10) -> pd.Series:
    """b_own_netr: mean net R of the same stock's same-strategy setups on PRIOR days within
    `window` (calendar), NaN with fewer than `min_n`. Same-day setups are excluded."""
    day = pd.to_datetime(ds["day"])
    out = pd.Series(np.nan, index=ds.index)
    ok = ds["net_r"].notna()
    for (_, _), g in ds[ok].assign(_d=day[ok]).groupby(["symbol", "strategy"]):
        per = g.groupby("_d")["net_r"].agg(["sum", "count"]).sort_index()
        s = per["sum"].rolling(window, closed="left").sum()
        c = per["count"].rolling(window, closed="left").sum()
        m = (s / c).where(c >= min_n)
        out.loc[g.index] = m.reindex(g["_d"]).to_numpy()
    # setups that never filled still get the feature of their day
    rest = ds.index[~ok]
    if len(rest):
        key = ds.loc[ok, ["symbol", "strategy", "day"]].assign(v=out[ok]).drop_duplicates(["symbol", "strategy", "day"])
        mp = key.set_index(["symbol", "strategy", "day"])["v"]
        idx = pd.MultiIndex.from_frame(ds.loc[rest, ["symbol", "strategy", "day"]])
        out.loc[rest] = mp.reindex(idx).to_numpy()
    return out


# ---------------------------------------------------------------------------------------------
# Per-symbol build
# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class BuildSpec:
    name: str  # output folder under datasets/r8/
    start: date
    end: date
    baseline_draws: int = 3
    grid: bool = True
    cost: CostModel = DEFAULT_COST


def _member_days(sym: str, days: np.ndarray) -> np.ndarray:
    from .universe_sp500 import membership_intervals

    ok = np.zeros(len(days), dtype=bool)
    for s, e in membership_intervals(sym):
        ok |= (days >= s) & (days < e)
    return ok


def _setup_rows(sym, setups, df, lab, market, beh, cost, rng, draws) -> list[dict]:
    from ..ml.features import setup_features

    rows = []
    for s in setups:
        i = int(lab.pos[s.timestamp])
        g = lab.gross_r(i, s)
        if g is None:
            continue
        net, net_out, skip, bps = lab.net_r(i, s, cost)
        d = s.timestamp.date()
        row = {
            "symbol": sym, "strategy": s.strategy, "side": s.side, "timestamp": s.timestamp, "day": d,
            "entry": s.entry, "stop": s.stop, "target": s.target,
            **{f"x_{k}": v for k, v in setup_features(s, df, market).items()},
            "outcome": g[0], "r_multiple": g[1], "bars_held": g[2], "hit_target": int(g[0] == "target"),
            "slippage_bps": bps, "net_r": net, "net_outcome": net_out,
            "cost_r": g[1] - net if skip is None else np.nan, "skip_reason": skip,
            "risk_pct": s.risk_per_share / s.entry * 100,
        }
        if beh is not None and d in beh.index:
            row.update(beh.loc[d].to_dict())
        if draws:
            row["baseline_net_r"] = lab.baseline(i, s, cost, rng, draws=draws)
        rows.append(row)
    return rows


def grid_setups(df: pd.DataFrame, sym: str, start_ts, or_minutes: int, rvols=GRID_RVOL,
                cost: CostModel = DEFAULT_COST) -> dict[float, list[Setup]]:
    """For each rel-volume threshold t, exactly what
    WiderStops(OpeningRangeBreakout(ORBParams(or_minutes, min_rel_volume=t)), floor).scan(...)
    returns, from ONE pass of ORB's evaluate (the threshold only filters events, and scan keeps
    the first passing event per (day, side)). df must carry the or_minutes opening range."""
    from ..strategies.stops import resize

    inner = OpeningRangeBreakout(ORBParams(or_minutes=or_minutes, min_rel_volume=-np.inf))
    first = max(1, int(df.index.searchsorted(start_ts)))
    mask = np.array(inner.prefilter(df), dtype=bool, copy=True)
    mask[:first] = False
    events = [e for e in (inner.evaluate(df, int(i), sym) for i in np.flatnonzero(mask)) if e is not None]
    p = StopParams(max_cost_r=FLOOR, target="scale", cost=cost)
    out = {}
    for t in rvols:
        seen, kept = set(), []
        for e in events:
            if not e.features.get("rel_volume", -np.inf) >= t:
                continue
            key = (e.timestamp.date(), e.side)
            if key in seen:
                continue
            seen.add(key)
            slip = p.cost.slippage_bps(e.features.get("atr_pct")) / 1e4
            floors = [f for f in (0.0, 2 * slip * e.entry / p.max_cost_r) if np.isfinite(f)]
            r = resize(e, max(floors), p)
            if r is not None:
                kept.append(r)
        out[t] = kept
    return out


def _grid_rows(sym, df, lab, start_ts, member_ok_day, cost) -> list[dict]:
    from ..indicators import add_opening_range

    rows = []
    for L in GRID_OR:
        add_opening_range(df, L)
        for t, setups in grid_setups(df, sym, start_ts, L, cost=cost).items():
            for s in setups:
                if not member_ok_day(s.timestamp.date()):
                    continue
                i = int(lab.pos[s.timestamp])
                sign = 1.0 if s.side == "long" else -1.0
                for rr in GRID_RR:
                    s2 = replace(s, target=s.entry + sign * rr * s.risk_per_share)
                    g = lab.gross_r(i, s2)
                    if g is None:
                        continue
                    net, net_out, skip, _ = lab.net_r(i, s2, cost)
                    rows.append({"symbol": sym, "strategy": "orb", "timestamp": s.timestamp, "day": s.timestamp.date(),
                                 "side": s.side, "net_outcome": net_out,
                                 "or_minutes": L, "min_rvol": t, "rr": rr, "r_multiple": g[1], "net_r": net,
                                 "cost_r": g[1] - net if skip is None else np.nan, "skip_reason": skip,
                                 "risk_pct": s.risk_per_share / s.entry * 100,
                                 "rel_volume": s.features.get("rel_volume", np.nan)})
    add_opening_range(df, 15)
    return rows


def build_symbol(sym: str, spec: BuildSpec) -> tuple[pd.DataFrame, pd.DataFrame]:
    from ..indicators import prepare
    from ..ml.features import add_context_columns

    _check_end(spec.end)
    bars, closes = load_bars(sym, spec.start - timedelta(days=WARMUP_CAL_DAYS), spec.end)
    if bars.empty:
        return pd.DataFrame(), pd.DataFrame()
    df = add_context_columns(prepare(bars, closes=closes))
    market, spy_daily = market_context(spec.start, spec.end)
    beh = behaviour_daily(df, spy_daily)
    lab = FastLabeler(df)
    rng = np.random.default_rng(zlib.crc32(sym.encode()))
    start_ts = pd.Timestamp(spec.start, tz="America/New_York")
    end_day = spec.end
    uniq_days = np.array(sorted(set(df.index.date)))
    mem = dict(zip(uniq_days, _member_days(sym, uniq_days)))

    def ok_day(d):
        return mem.get(d, False) and d <= end_day

    rows = []
    for strat in h1_strategies():
        setups = [s for s in strat.scan(df, sym, start=start_ts) if ok_day(s.timestamp.date())]
        rows.extend(_setup_rows(sym, setups, df, lab, market, beh, spec.cost, rng, spec.baseline_draws))
    grid = _grid_rows(sym, df, lab, start_ts, ok_day, spec.cost) if spec.grid else []
    return pd.DataFrame(rows), pd.DataFrame(grid)


def _task(args):
    sym, spec = args
    out = OUT_DIR / spec.name
    p, pg = out / f"{sym}.parquet", out / f"{sym}__grid.parquet"
    if p.exists() and (pg.exists() or not spec.grid):
        return sym, -1
    rows, grid = build_symbol(sym, spec)
    out.mkdir(parents=True, exist_ok=True)
    if spec.grid:
        grid.to_parquet(pg)
    rows.to_parquet(p)
    return sym, len(rows)


def build(spec: BuildSpec, symbols: list[str], workers: int = 2, log=print) -> None:
    import time
    from concurrent.futures import ProcessPoolExecutor, as_completed

    t0 = time.time()
    tasks = [(s, spec) for s in symbols]
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_task, t): t[0] for t in tasks}
        for f in as_completed(futs):
            done += 1
            try:
                sym, n = f.result()
                msg = "cached" if n < 0 else f"{n} setups"
            except Exception as exc:
                sym, msg = futs[f], f"FAILED {exc!r}"
            el = time.time() - t0
            log(f"[build {spec.name}] {done}/{len(tasks)} {sym}: {msg} ({el / 60:.1f} min, "
                f"ETA {el / done * (len(tasks) - done) / 60:.0f} min)")


def load_built(name: str, grid: bool = False) -> pd.DataFrame:
    files = sorted((OUT_DIR / name).glob("*__grid.parquet" if grid else "*.parquet"))
    if not grid:
        files = [f for f in files if not f.name.endswith("__grid.parquet")]
    frames = [pd.read_parquet(f) for f in files]
    frames = [f for f in frames if len(f)]
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True).sort_values(["timestamp", "symbol"]).reset_index(drop=True)
