"""R10 (issue #75): per-(symbol, day) snapshot table and the cross-sectional panel.

Step 1, the snapshot. Minute bars for ~770 S&P 500 names over 11 years do not fit in memory, so
each symbol is read once (the 2016-2023 symbol-year archive plus the 2024-01-02..2026-09-30
per-day dev cache) and reduced to ONE compact row per (symbol, session):

    open, p0945, p0946, p1000, p1530, p1531, p1555, close,      (price = close of the LAST
    half-hour prices p1030 .. p1500 (-> 13 half-hour returns),   minute bar stamped BEFORE that
    vol (total), vol_0945, vol_1530, vol_1555, high, low,        time; p0946 = close of the 09:45
    atr_open, atr_1530, atr_close, atr_day, n_bars              bar, the entry one minute after
                                                                 the 09:45 decision)

atr_* = mean 1-minute (high - low) / close in % over 09:30-09:44, 15:00-15:29, 15:30-close and the
whole day: the cost model's "1-min ATR%" at each trade time. On 13:00 early closes every price at
or after the close time is NaN (no 15:30 decision, no 15:55 exit that day).

Step 2, the panel. The snapshot is pivoted into (session x symbol) matrices (`Wide`). Membership
comes from `universe_sp500` (point in time) and sectors from `sector_of`. Residuals:
    beta_d  = cov / var of daily close-to-close returns vs SPY over the 60 sessions BEFORE d
              (>= 40 valid pairs; strictly before the day, so it never sees day d)
    resid   = r - beta_d * r_SPY(same interval) - leave-one-out equal-weight sector mean of the
              same (r - beta * r_SPY) among that day's members.
`long_panel` stacks the matrices into one row per (member, day, decision time).

HOLDOUT: nothing on or after 2026-10-01 is ever read. Dev files are selected by the date in their
file name BEFORE any file is opened, and every loader asserts the last session is <= LAST_DAY.
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from datetime import date, time
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import get_settings
from ..ml.dataset import DATASET_DIR

HOLDOUT_START = date(2026, 10, 1)
FIRST_DAY = date(2016, 1, 4)
ARCHIVE_LAST = date(2023, 12, 29)
DEV_FIRST = date(2024, 1, 2)
LAST_DAY = date(2026, 9, 30)
SNAP_DIR = DATASET_DIR / "r10_snap"
SNAP_FILE = DATASET_DIR / "r10_snapshot.parquet"
MARKET = "SPY"

# minute-of-day (h*60+m) cut-offs: "price at T" = close of the last bar stamped < T
T = {"p0945": 585, "p0946": 586, "p1000": 600, "p1030": 630, "p1100": 660, "p1130": 690, "p1200": 720,
     "p1230": 750, "p1300": 780, "p1330": 810, "p1400": 840, "p1430": 870, "p1500": 900, "p1530": 930,
     "p1531": 931, "p1555": 955}
HALF_HOURS = ["p1000", "p1030", "p1100", "p1130", "p1200", "p1230", "p1300", "p1330", "p1400", "p1430",
              "p1500", "p1530"]
SNAP_COLS = (["open", *T.keys(), "close", "high", "low", "vol", "vol_0945", "vol_1530", "vol_1555",
              "atr_open", "atr_1530", "atr_close", "atr_day", "n_bars"])


def check_no_holdout(days) -> None:
    days = list(days)
    if days and max(days) >= HOLDOUT_START:
        raise RuntimeError(f"R10 must never read data on or after {HOLDOUT_START} (got {max(days)})")


# ------------------------------------------------------------------------------------------------
# sessions
# ------------------------------------------------------------------------------------------------
def session_closes() -> dict[date, int]:
    """Every session FIRST_DAY..LAST_DAY -> close minute-of-day (960 or 780), from cached files
    only: the archive sessions (SPY's archive daily bars + the NYSE early-close list) and the
    cached trading calendar (calendar.json) for the dev period. Never calls a trading API."""
    from ..data.historical import ARCHIVE_EARLY_CLOSES, archive_session_closes

    out = {d: (780 if d in ARCHIVE_EARLY_CLOSES else 960) for d in archive_session_closes(FIRST_DAY, ARCHIVE_LAST)}
    cal = json.loads((get_settings().cache_dir / "calendar.json").read_text())
    for k, v in cal.items():
        if k.startswith("_"):
            continue
        d = date.fromisoformat(k)
        if DEV_FIRST <= d <= LAST_DAY:
            c = time.fromisoformat(v[1])
            out[d] = c.hour * 60 + c.minute
    check_no_holdout(out)
    return dict(sorted(out.items()))


# ------------------------------------------------------------------------------------------------
# minute bars -> snapshot rows
# ------------------------------------------------------------------------------------------------
def dev_files(sym: str, closes: dict[date, int]) -> list[Path]:
    """Dev-cache files for `sym`, chosen by file name (never opened if outside DEV_FIRST..LAST_DAY)."""
    d = get_settings().cache_dir / "sip_split" / sym
    if not d.exists():
        return []
    out = []
    for name in os.listdir(d):
        if not name.endswith(".parquet"):
            continue
        try:
            day = date.fromisoformat(name[:10])
        except ValueError:
            continue
        if DEV_FIRST <= day <= LAST_DAY and day < HOLDOUT_START and day in closes:
            out.append(d / name)
    return sorted(out)


def load_symbol_bars(sym: str, closes: dict[date, int]) -> pd.DataFrame:
    """Regular-hours 1-minute bars FIRST_DAY..LAST_DAY: the archive (2016-2023) + the dev cache."""
    frames = []
    root = get_settings().cache_dir / "sip_split_archive" / sym
    for y in range(FIRST_DAY.year, ARCHIVE_LAST.year + 1):
        p = root / f"{y}.parquet"
        if p.exists():
            f = pd.read_parquet(p)
            if len(f):
                frames.append(f)
    for p in dev_files(sym, closes):
        f = pd.read_parquet(p)
        if len(f):
            frames.append(f)
    if not frames:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    df = pd.concat(frames)
    df = df[~df.index.duplicated(keep="first")].sort_index()
    return df


def snapshot_from_bars(df: pd.DataFrame, closes: dict[date, int]) -> pd.DataFrame:
    """One row per session (index = date) from 1-minute bars."""
    if df.empty:
        return pd.DataFrame(columns=SNAP_COLS, dtype="float32")
    idx = df.index
    day = np.asarray(idx.date)
    mod = np.asarray(idx.hour * 60 + idx.minute)
    cmin = pd.Series(day).map(closes).to_numpy(dtype=float)  # NaN = not a session
    keep = (mod >= 570) & (mod < cmin)  # regular hours, before the (early) close
    df = df[keep]
    day, mod, cmin = day[keep], mod[keep], cmin[keep]
    if df.empty:
        return pd.DataFrame(columns=SNAP_COLS, dtype="float32")
    check_no_holdout(set(day))
    g_all = pd.DataFrame({"day": day, "mod": mod, "o": df["open"].to_numpy(float), "h": df["high"].to_numpy(float),
                          "l": df["low"].to_numpy(float), "c": df["close"].to_numpy(float),
                          "v": df["volume"].to_numpy(float)})
    g_all["rng"] = (g_all["h"] - g_all["l"]) / g_all["c"] * 100
    by = g_all.groupby("day", sort=True)
    out = pd.DataFrame({"open": by["o"].first(), "close": by["c"].last(), "high": by["h"].max(),
                        "low": by["l"].min(), "vol": by["v"].sum(), "atr_day": by["rng"].mean(),
                        "n_bars": by["c"].size()})
    for name, t in T.items():
        sub = g_all[g_all["mod"] < t]
        out[name] = sub.groupby("day")["c"].last()
    for name, t in (("vol_0945", 585), ("vol_1530", 930), ("vol_1555", 955)):
        out[name] = g_all[g_all["mod"] < t].groupby("day")["v"].sum()
    for name, lo, hi in (("atr_open", 570, 585), ("atr_1530", 900, 930), ("atr_close", 930, 2000)):
        out[name] = g_all[(g_all["mod"] >= lo) & (g_all["mod"] < hi)].groupby("day")["rng"].mean()
    # early closes: prices / volumes at or after the close do not exist
    cm = pd.Series(out.index).map(closes).to_numpy(dtype=float)
    for name, t in T.items():
        out.loc[t >= cm, name] = np.nan
    for name, t in (("vol_1530", 930), ("vol_1555", 955)):
        out.loc[t >= cm, name] = np.nan
    out.loc[930 >= cm, "atr_1530"] = np.nan
    out.loc[930 >= cm, "atr_close"] = np.nan
    return out[SNAP_COLS].astype("float32")


def _snap_task(args) -> tuple[str, int]:
    sym, closes = args
    p = SNAP_DIR / f"{sym}.parquet"
    if p.exists():
        return sym, -1
    snap = snapshot_from_bars(load_symbol_bars(sym, closes), closes)
    snap.index = pd.to_datetime(snap.index)
    snap.index.name = "day"
    tmp = p.with_suffix(".tmp")
    snap.to_parquet(tmp)
    os.replace(tmp, p)
    return sym, len(snap)


def build_snapshot(symbols: list[str], workers: int = 2, log=print) -> pd.DataFrame:
    """Per-symbol snapshot files (resumable), then one long table SNAP_FILE."""
    import time as _t

    SNAP_DIR.mkdir(parents=True, exist_ok=True)
    closes = session_closes()
    syms = sorted(set(symbols) | {MARKET})
    t0 = _t.time()
    todo = [(s, closes) for s in syms]
    done = 0
    if workers <= 1:
        it = map(_snap_task, todo)
    else:
        ex = ProcessPoolExecutor(max_workers=min(workers, 2))
        it = ex.map(_snap_task, todo, chunksize=2)
    for sym, n in it:
        done += 1
        if done % 20 == 0 or n >= 0:
            log(f"[snapshot] {done}/{len(syms)} {sym}: {'cached' if n < 0 else f'{n} days'} ({_t.time() - t0:.0f}s)")
    if workers > 1:
        ex.shutdown()
    return combine_snapshot(syms)


def combine_snapshot(symbols: list[str]) -> pd.DataFrame:
    frames = []
    for s in sorted(symbols):
        p = SNAP_DIR / f"{s}.parquet"
        if p.exists():
            f = pd.read_parquet(p)
            if len(f):
                f = f.reset_index()
                f.insert(0, "symbol", s)
                frames.append(f)
    snap = pd.concat(frames, ignore_index=True)
    check_no_holdout(snap["day"].dt.date.unique())
    snap.to_parquet(SNAP_FILE)
    return snap


def load_snapshot() -> pd.DataFrame:
    snap = pd.read_parquet(SNAP_FILE)
    check_no_holdout(snap["day"].dt.date.unique())
    return snap


SPLIT_RATIOS = np.array([2, 3, 4, 5, 10, 1 / 2, 1 / 3, 1 / 4, 1 / 5, 1 / 10])
PRICE_COLS = ["open", *T.keys(), "close", "high", "low"]
VOL_COLS = ["vol", "vol_0945", "vol_1530", "vol_1555"]
# Overnight jumps at an integer split ratio that were checked by hand (before any R10 result) and
# are split-adjustment mismatches between archive files requested with different `asof` dates.
# The scan also finds FRC 2023-03-13 (x0.327): a real crash, so it is NOT in this list.
KNOWN_BREAKS = {("AA", "2016-11-01"), ("DD", "2017-01-03"), ("EVHC", "2016-12-02")}


def split_like_jumps(snap: pd.DataFrame, tol: float = 0.03) -> pd.DataFrame:
    """Rows whose open / previous row's close is within `tol` (log) of an integer split ratio."""
    snap = snap.sort_values(["symbol", "day"]).reset_index(drop=True)
    ratio = (snap["open"] / snap.groupby("symbol")["close"].shift(1)).to_numpy(dtype=float)
    dist = np.full(len(ratio), np.inf)
    ok = np.isfinite(ratio) & (ratio > 0)
    dist[ok] = np.abs(np.log(ratio[ok, None] / SPLIT_RATIOS[None, :])).min(1)
    out = snap.loc[dist < tol, ["symbol", "day"]].copy()
    out["ratio"] = ratio[dist < tol]
    return out


def repair_breaks(snap: pd.DataFrame, known: set[tuple[str, str]] = KNOWN_BREAKS) -> tuple[pd.DataFrame, list[tuple[str, str, float]]]:
    """Back-adjust a symbol's earlier rows at each KNOWN split-adjustment break (prices x ratio,
    volumes / ratio). Returns the repaired table and the breaks applied."""
    snap = snap.sort_values(["symbol", "day"]).reset_index(drop=True)
    breaks = []
    factor = np.ones(len(snap))
    syms = snap["symbol"].to_numpy()
    days = snap["day"].dt.strftime("%Y-%m-%d").to_numpy()
    for sym, day in sorted(known):
        hit = np.flatnonzero((syms == sym) & (days == day))
        if not len(hit) or hit[0] == 0 or syms[hit[0] - 1] != sym:
            continue
        i = hit[0]
        r = float(snap.at[i, "open"] / snap.at[i - 1, "close"])
        breaks.append((sym, day, round(r, 4)))
        factor[(syms == sym) & (np.arange(len(snap)) < i)] *= r
    if breaks:
        snap[PRICE_COLS] = snap[PRICE_COLS].mul(factor, axis=0).astype("float32")
        snap[VOL_COLS] = snap[VOL_COLS].div(factor, axis=0).astype("float32")
    return snap, breaks


# ------------------------------------------------------------------------------------------------
# wide (session x symbol) matrices
# ------------------------------------------------------------------------------------------------
@dataclass
class Wide:
    days: np.ndarray  # datetime.date, sorted, every session FIRST_DAY..LAST_DAY
    syms: list[str]
    f: dict[str, np.ndarray] = field(default_factory=dict)  # field -> (D, N) float64
    member: np.ndarray | None = None  # (D, N) bool, point-in-time S&P 500 member that day
    sector: np.ndarray | None = None  # (N,) int sector code (-1 unknown)
    spy: dict[str, np.ndarray] = field(default_factory=dict)  # field -> (D,)

    @property
    def D(self) -> int:
        return len(self.days)

    @property
    def N(self) -> int:
        return len(self.syms)

    def shift(self, a: np.ndarray, k: int) -> np.ndarray:
        """Value k sessions earlier (k > 0) or later (k < 0); NaN outside the sample."""
        out = np.full_like(a, np.nan, dtype=float)
        if k > 0:
            out[k:] = a[:-k]
        elif k < 0:
            out[:k] = a[-k:]
        else:
            out[:] = a
        return out


def build_wide(snap: pd.DataFrame, closes: dict[date, int] | None = None, history: pd.DataFrame | None = None) -> Wide:
    from .universe_sp500 import SECTORS, load_history, member_mask

    h = load_history() if history is None else history
    days = np.array(sorted(closes) if closes is not None else sorted(snap["day"].dt.date.unique()))
    check_no_holdout(days)
    snap = snap.copy()
    snap["d"] = snap["day"].dt.date
    syms = sorted(s for s in snap["symbol"].unique() if s != MARKET)
    w = Wide(days=days, syms=syms)
    di = {d: k for k, d in enumerate(days)}
    si = {s: k for k, s in enumerate(syms)}
    stock = snap[snap["symbol"] != MARKET]
    stock = stock[stock["d"].isin(di)]
    r = stock["d"].map(di).to_numpy()
    c = stock["symbol"].map(si).to_numpy()
    spy = snap[snap["symbol"] == MARKET].set_index("d")
    for col in SNAP_COLS:
        a = np.full((w.D, w.N), np.nan)
        a[r, c] = stock[col].to_numpy(dtype=float)
        w.f[col] = a
        w.spy[col] = spy[col].reindex(days).to_numpy(dtype=float)
    # membership on each day (point in time)
    grid_s = pd.Series(np.repeat(np.array(syms, dtype=object)[None, :], w.D, 0).ravel())
    grid_d = pd.Series(np.repeat(days, w.N))
    w.member = member_mask(grid_s, grid_d, h).to_numpy().reshape(w.D, w.N)
    sec_map = {}
    for s in syms:
        rows = h[h["ticker"] == s]
        sec_map[s] = SECTORS.index(rows.iloc[-1]["sector"]) if len(rows) and rows.iloc[-1]["sector"] in SECTORS else -1
    w.sector = np.array([sec_map[s] for s in syms])
    return w


# ------------------------------------------------------------------------------------------------
# beta and residuals
# ------------------------------------------------------------------------------------------------
def rolling_beta(r: np.ndarray, rm: np.ndarray, window: int = 60, min_obs: int = 40) -> np.ndarray:
    """beta[d] from days d-window .. d-1 (strictly before d), pairwise-valid observations."""
    m = np.isfinite(r) & np.isfinite(rm)[:, None]
    x = np.where(m, rm[:, None], 0.0)
    y = np.where(m, r, 0.0)
    mm = m.astype(float)

    def roll(a):  # sum over the previous `window` rows, excluding the current row
        cs = np.vstack([np.zeros((1, a.shape[1])), np.cumsum(a, axis=0)])
        d = np.arange(a.shape[0])
        return cs[d] - cs[np.maximum(0, d - window)]  # cs[d] = sum of rows 0..d-1

    n, sx, sy, sxy, sxx = roll(mm), roll(x), roll(y), roll(x * y), roll(x * x)
    with np.errstate(invalid="ignore", divide="ignore"):
        cov = sxy / n - (sx / n) * (sy / n)
        var = sxx / n - (sx / n) ** 2
        beta = cov / var
    beta[(n < min_obs) | ~np.isfinite(beta)] = np.nan
    return beta


def loo_sector_mean(x: np.ndarray, valid: np.ndarray, sector: np.ndarray) -> np.ndarray:
    """Leave-one-out equal-weight mean of x over the other valid names in the same sector, per row.
    NaN where a name has no valid sector peer."""
    out = np.full(x.shape, np.nan)
    xv = np.where(valid, x, 0.0)
    for s in np.unique(sector):
        if s < 0:
            continue
        cols = sector == s
        tot = xv[:, cols].sum(1, keepdims=True)
        cnt = valid[:, cols].sum(1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            loo = (tot - xv[:, cols]) / (cnt - valid[:, cols])
        loo[~np.isfinite(loo)] = np.nan
        out[:, cols] = loo
    return out


def residual(r: np.ndarray, rm: np.ndarray, beta: np.ndarray, member: np.ndarray, sector: np.ndarray,
             use_beta: bool = True) -> np.ndarray:
    """r - beta * r_SPY - leave-one-out sector mean of (r - beta * r_SPY), members only."""
    x = r - (beta * rm[:, None] if use_beta else 0.0)
    valid = member & np.isfinite(x) & (sector >= 0)[None, :]
    out = x - loo_sector_mean(x, valid, sector)
    out[~valid] = np.nan
    return out


def daily_returns(w: Wide) -> tuple[np.ndarray, np.ndarray]:
    c = w.f["close"]
    return c / w.shift(c, 1) - 1, w.spy["close"] / np.r_[np.nan, w.spy["close"][:-1]] - 1


def ensure_beta(w: Wide) -> np.ndarray:
    if "beta" not in w.f:
        r, rm = daily_returns(w)
        w.f["beta"] = rolling_beta(r, rm)
    return w.f["beta"]


def resid_interval(w: Wide, p1: np.ndarray, p0: np.ndarray, m1: np.ndarray, m0: np.ndarray, use_beta: bool = True) -> np.ndarray:
    """Residual return p0 -> p1 (stock price matrices) vs SPY m0 -> m1 (vectors)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        r = p1 / p0 - 1
        rm = m1 / m0 - 1
    return residual(r, rm, ensure_beta(w), w.member, w.sector, use_beta=use_beta)


def rank_cs(a: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
    """Within-row rank scaled to [-0.5, 0.5] (average ties); NaN where invalid."""
    ok = np.isfinite(a) if valid is None else (valid & np.isfinite(a))
    df = pd.DataFrame(np.where(ok, a, np.nan))
    rk = df.rank(axis=1, method="average")
    n = ok.sum(1)[:, None].astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = (rk.to_numpy() - 1) / (n - 1) - 0.5
    out[n.ravel() < 2] = np.nan
    out[~ok] = np.nan
    return out


# ------------------------------------------------------------------------------------------------
# targets
# ------------------------------------------------------------------------------------------------
HORIZONS = {
    # name: (decision time, horizon in sessions for embargo / NW lags)
    "i0945": ("0945", 0),
    "i1530": ("1530", 0),
    "d1": ("close", 1),
    "d5": ("close", 5),
}


def raw_target(w: Wide, h: str) -> tuple[np.ndarray, np.ndarray]:
    """(stock raw forward return, SPY raw forward return) from the entry price of decision day d."""
    f, s = w.f, w.spy
    with np.errstate(invalid="ignore", divide="ignore"):
        if h == "i0945":
            return f["p1555"] / f["p0946"] - 1, s["p1555"] / s["p0946"] - 1
        if h == "i1530":
            return f["p1555"] / f["p1531"] - 1, s["p1555"] / s["p1531"] - 1
        k = 1 if h == "d1" else 5
        c, sc = f["close"], s["close"]
        return w.shift(c, -k) / c - 1, np.r_[sc[k:], np.full(k, np.nan)] / sc - 1


def target(w: Wide, h: str) -> np.ndarray:
    """Forward residual return for horizon h (beta of decision day d, members of day d)."""
    r, rm = raw_target(w, h)
    return residual(r, rm, ensure_beta(w), w.member, w.sector)


def long_panel(w: Wide, signals: dict[str, dict[str, np.ndarray]], targets: dict[str, np.ndarray]) -> pd.DataFrame:
    """One row per (member, day, decision time). signals[decision][name] -> (D, N) rank matrix;
    targets[h] -> (D, N). Rows only where the name was a member that day."""
    from .universe_sp500 import SECTORS

    rows = []
    di, si = np.nonzero(w.member)
    sec_names = np.array([SECTORS[k] if k >= 0 else "" for k in w.sector])
    decs = ["0945", "1530", "close"]
    for dec in decs:
        df = pd.DataFrame({"day": pd.to_datetime(w.days[di]),
                           "symbol": pd.Categorical(np.array(w.syms)[si], categories=w.syms),
                           "sector": pd.Categorical(sec_names[si], categories=sorted(set(sec_names))),
                           "decision": pd.Categorical([dec] * len(di), categories=decs)})
        for name, a in signals.get(dec, {}).items():
            df[f"s_{name}"] = a[di, si].astype("float32")
        for h, (d_, _) in HORIZONS.items():
            if d_ == dec and h in targets:
                df[f"y_{h}"] = targets[h][di, si].astype("float32")
        rows.append(df)
    return pd.concat(rows, ignore_index=True)
