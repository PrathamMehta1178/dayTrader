"""R7 (#55): the candidate-grid dataset, built fast.

`ScheduledEntry` emits two candidates (long, short) for every symbol at every grid slot: ~1.5M rows
over the dev period. Running `label_setup` / `simulate_fill` row by row would take hours, so this
module labels whole windows with numpy. The result is identical to `backtest.simulate_fill` and
`ml.labeling.label_setup` (tests/test_r7.py checks it row by row):

- gross label: entry at the signal close, path from the next bar, triple barrier (stop first if a bar
  touches both; gaps through a level exit at the open), time exit at the last bar's close;
- net label: fill at the next bar's open +/- slippage, skipped as "gapped" if the open or the slipped
  fill is at/through a level, same path, stop and time exits pay slippage again;
- R is measured in the candidate's planned risk per share (as in ml/dataset.build_rows).

Features (`R7_FEATURES`, separate from ml/features.FEATURES so saved models are unaffected):
- the stock's own state: existing setup/context/regime columns, multi-horizon returns (5/15/30/60
  min, same day), volume trend, 15-min ATR;
- SPY at the same minute;
- cross-sectional ranks: each key feature's percentile across all symbols at the same minute.
  These use only values at that minute, which are themselves causal.
Directional features are *side-aligned* (multiplied by +1 for long, -1 for short; pairs such as
distance from day high/low are swapped), so the long and short candidates of one symbol are mirror
images and one model learns "is a trade in this direction good" from both. `side` itself is kept, so
a market-wide drift can still be learned.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from ..costs import DEFAULT_COST
from ..data.calendar import session_closes
from ..data.historical import NY, get_bars
from ..indicators import prepare
from ..strategies.scheduled import MARKER, ScheduledEntry, ScheduledParams
from .features import add_context_columns, market_frame

WARMUP_DAYS = 35
MARKET_SYMBOL = "SPY"
EXIT_MINUTES_BEFORE_CLOSE = 5
OUTCOMES = np.array(["stop", "target", "time"], dtype=object)

# ------------------------------------------------------------------------------------------------
# feature lists
# ------------------------------------------------------------------------------------------------
NONDIR = [
    "rel_volume", "atr_pct", "or_width_pct", "minutes_since_open", "minutes_to_close", "risk_pct", "atr15_pct",
    "prior_day_range_pct", "adr_pct", "range_exhaustion", "trend_day_score", "realized_vol", "vol_trend",
    "mkt_realized_vol", "mkt_range_exhaustion", "day_of_week",
]
# raw column -> aligned feature name (value x side); `_c` columns are centered first
DIR = {
    "vwap_dev_pct": "al_vwap_dev_pct",
    "rsi_c": "al_rsi",
    "ret_since_open_pct": "al_ret_since_open",
    "gap_pct": "al_gap",
    "ret_5": "al_ret_5",
    "ret_15": "al_ret_15",
    "ret_30": "al_ret_30",
    "ret_60": "al_ret_60",
    "rel_ret_since_open": "al_rel_ret_since_open",
    "trend_ret_adr": "al_trend_ret_adr",
    "time_above_vwap_c": "al_time_vwap_side",
    "mkt_ret_since_open_pct": "al_mkt_ret_since_open",
    "mkt_vwap_dev_pct": "al_mkt_vwap_dev",
    "mkt_rsi_c": "al_mkt_rsi",
}
# (long value, short value) pairs: long gets (a, b), short gets (b, a) times `sign`
PAIRS = {
    "al_dist_ext_with": ("dist_from_high_pct", "dist_from_low_pct", 1.0),  # room to the day's extreme in trade dir
    "al_dist_ext_against": ("dist_from_low_pct", "dist_from_high_pct", 1.0),
    "al_dist_prior_ext_with": ("dist_prior_high_pct", "dist_prior_low_pct", -1.0),  # short: -(dist_prior_low)
    "al_dist_prior_ext_against": ("dist_prior_low_pct", "dist_prior_high_pct", -1.0),
}
XS_DIR = ["ret_15", "ret_60", "ret_since_open_pct", "gap_pct", "vwap_dev_pct", "rsi_c", "trend_ret_adr"]
XS_NONDIR = ["rel_volume", "vol_trend", "atr15_pct", "range_exhaustion", "realized_vol"]

R7_FEATURES = (
    ["side"] + NONDIR + list(DIR.values()) + list(PAIRS)
    + [f"xs_{c}" for c in XS_DIR] + [f"xs_{c}" for c in XS_NONDIR]
)
RAW_COLS = sorted(set(NONDIR) | set(DIR) | {a for a, _, _ in PAIRS.values()} | {b for _, b, _ in PAIRS.values()})


# ------------------------------------------------------------------------------------------------
# path walking (vectorized label_setup / simulate_fill)
# ------------------------------------------------------------------------------------------------
def walk(O, H, L, C, valid, long: bool, stop, target):
    """O/H/L/C/valid: (n, W) windows of the bars after the signal. Returns (code, exit_price, offset)
    with code 0=stop, 1=target, 2=time, -1=no valid bar; offset = bars after the signal (1-based)."""
    stop, target = stop[:, None], target[:, None]
    if long:
        e1, e2, e3, e4 = O <= stop, O >= target, L <= stop, H >= target
    else:
        e1, e2, e3, e4 = O >= stop, O <= target, H >= stop, L <= target
    anyev = (e1 | e2 | e3 | e4) & valid
    has = anyev.any(axis=1)
    first = np.argmax(anyev, axis=1)
    r = np.arange(len(O))
    f1, f2, f3 = e1[r, first], e2[r, first], e3[r, first]
    o = O[r, first]
    s, t = stop[:, 0], target[:, 0]
    code = np.where(f1, 0, np.where(f2, 1, np.where(f3, 0, 1)))
    price = np.where(f1, o, np.where(f2, o, np.where(f3, s, t)))
    nvalid = valid.sum(axis=1)
    last = np.maximum(nvalid - 1, 0)
    time_px = C[r, last]
    code = np.where(has, code, np.where(nvalid > 0, 2, -1))
    price = np.where(has, price, time_px)
    off = np.where(has, first, last) + 1
    return code, price.astype(float), off


def label_grid(g: pd.DataFrame, idx: np.ndarray, p: ScheduledParams) -> dict:
    """Gross + net labels for both sides of every slot at rows `idx` of grid frame `g`."""
    n = len(g)
    W = p.max_bars
    O, H, L, C = (g[c].to_numpy(dtype=float) for c in ("open", "high", "low", "close"))
    mtc = g["minutes_to_close"].to_numpy(dtype=float)
    dord = np.array([d.toordinal() for d in g.index.date])
    j = idx[:, None] + np.arange(1, W + 1)[None, :]
    inb = j < n
    jj = np.minimum(j, n - 1)
    valid = inb & (dord[jj] == dord[idx][:, None]) & (mtc[jj] > EXIT_MINUTES_BEFORE_CLOSE)
    Ow, Hw, Lw, Cw = O[jj], H[jj], L[jj], C[jj]

    entry = C[idx]
    risk = g["sg_risk"].to_numpy(dtype=float)[idx]
    bps = g["sg_slip_bps"].to_numpy(dtype=float)[idx]
    slip = bps / 1e4
    has_next = (idx + 1 < n) & (dord[np.minimum(idx + 1, n - 1)] == dord[idx])
    raw_open = O[np.minimum(idx + 1, n - 1)]
    out = {}
    for side, sign in (("long", 1.0), ("short", -1.0)):
        long = side == "long"
        stop = entry - sign * risk
        target = entry + sign * p.rr * risk
        planned = np.abs(entry - stop)
        code, px, off = walk(Ow, Hw, Lw, Cw, valid, long, stop, target)
        gross_r = (px - entry) * sign / planned
        fill = raw_open * (1 + slip) if long else raw_open * (1 - slip)
        if long:
            gapped = (raw_open <= stop) | (raw_open >= target) | (fill <= stop) | (fill >= target)
        else:
            gapped = (raw_open >= stop) | (raw_open <= target) | (fill >= stop) | (fill <= target)
        market_exit = code != 1
        exit_px = np.where(market_exit, px * (1 - slip) if long else px * (1 + slip), px)
        net_r = (exit_px - fill) * sign / planned
        skip = np.where(~has_next, "no_next_bar", np.where(gapped, "gapped", np.where(code < 0, "no_exit_window", None)))
        ok = skip == None
        net_r = np.where(ok, net_r, np.nan)
        out[side] = {
            "stop": stop, "target": target, "code": code, "exit_price": px, "bars_held": off,
            "r_multiple": gross_r, "net_r": net_r, "skip_reason": skip, "slippage_bps": bps,
            "net_outcome": np.where(ok, OUTCOMES[np.clip(code, 0, 2)], None),
        }
    return out


# ------------------------------------------------------------------------------------------------
# per-symbol raw features
# ------------------------------------------------------------------------------------------------
def _same_day_ret(close: pd.Series, k: int) -> pd.Series:
    d = pd.Series(close.index.date, index=close.index)
    prev = close.shift(k).where(d.shift(k) == d)
    return (close / prev - 1) * 100


def add_grid_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Causal R7 columns on a prepared + context frame, in place."""
    d = df.index.date
    for k in (5, 15, 30, 60):
        df[f"ret_{k}"] = _same_day_ret(df["close"], k)
    v = df["volume"].groupby(d)
    v15 = v.rolling(15, min_periods=15).sum().reset_index(level=0, drop=True).reindex(df.index)
    v60 = v.rolling(60, min_periods=30).mean().reset_index(level=0, drop=True).reindex(df.index) * 15
    df["vol_trend"] = v15 / v60.where(v60 > 0)
    df["rsi_c"] = df["rsi"] - 50
    df["time_above_vwap_c"] = df["time_above_vwap"] - 0.5
    df["day_of_week"] = df.index.day_of_week.astype(float)
    return df


def symbol_slots(symbol: str, df: pd.DataFrame, start: date, end: date, market: pd.DataFrame | None,
                 p: ScheduledParams) -> pd.DataFrame:
    """One row per (symbol, slot): raw feature columns + labels for both sides (long_*, short_*)."""
    strat = ScheduledEntry(p)
    g = strat.grid_frame(df)
    add_grid_columns(g)
    days = g.index.date
    sel = g[MARKER].to_numpy() & (days >= start) & (days <= end)
    sel[0] = False
    idx = np.flatnonzero(sel)
    if len(idx) == 0:
        return pd.DataFrame()
    rows = g.iloc[idx]
    out = pd.DataFrame({"symbol": symbol, "timestamp": rows.index, "entry": rows["close"].to_numpy()})
    out["risk_pct"] = rows["sg_risk"].to_numpy() / out["entry"].to_numpy() * 100
    out["atr15_pct"] = rows["sg_atr15"].to_numpy() / out["entry"].to_numpy() * 100
    for c in RAW_COLS:
        if c in out.columns:
            continue
        if c.startswith("mkt_") or c == "mkt_rsi_c":
            continue
        out[c] = rows[c].to_numpy(dtype=float) if c in rows.columns else np.nan
    if market is not None:
        m = market.reindex(rows.index)
        for c in market.columns:
            out[c] = m[c].to_numpy(dtype=float)
        out["mkt_rsi_c"] = out["mkt_rsi"] - 50
    else:
        for c in ("mkt_ret_since_open_pct", "mkt_vwap_dev_pct", "mkt_rsi_c", "mkt_realized_vol", "mkt_range_exhaustion"):
            out[c] = np.nan
    out["rel_ret_since_open"] = out["ret_since_open_pct"] - out["mkt_ret_since_open_pct"]
    labs = label_grid(g, idx, p)
    for side, lab in labs.items():
        for k, v in lab.items():
            out[f"{side}_{k}"] = v
    return out


# ------------------------------------------------------------------------------------------------
# cross-section + expansion to candidates
# ------------------------------------------------------------------------------------------------
def add_cross_sectional(slots: pd.DataFrame) -> pd.DataFrame:
    """Percentile rank of each key feature across all symbols at the same timestamp."""
    grp = slots.groupby("timestamp", sort=False)
    for c in XS_DIR + XS_NONDIR:
        slots[f"xsraw_{c}"] = grp[c].rank(pct=True)
    return slots


def expand_sides(slots: pd.DataFrame, strategy_name: str = "scheduled") -> pd.DataFrame:
    """Two candidate rows per slot with side-aligned features, labels and identifiers."""
    parts = []
    for side, sign in (("long", 1.0), ("short", -1.0)):
        f = {"symbol": slots["symbol"].to_numpy(), "strategy": strategy_name, "side": side,
             "timestamp": slots["timestamp"].to_numpy(), "entry": slots["entry"].to_numpy(),
             "stop": slots[f"{side}_stop"].to_numpy(), "target": slots[f"{side}_target"].to_numpy(),
             "x_side": sign}
        for c in NONDIR:
            f[f"x_{c}"] = slots[c].to_numpy(dtype=float)
        for raw, name in DIR.items():
            f[f"x_{name}"] = sign * slots[raw].to_numpy(dtype=float)
        for name, (a, b, ssign) in PAIRS.items():
            f[f"x_{name}"] = slots[a].to_numpy(dtype=float) if side == "long" else ssign * slots[b].to_numpy(dtype=float)
        for c in XS_DIR:
            f[f"x_xs_{c}"] = sign * (slots[f"xsraw_{c}"].to_numpy(dtype=float) - 0.5)
        for c in XS_NONDIR:
            f[f"x_xs_{c}"] = slots[f"xsraw_{c}"].to_numpy(dtype=float)
        code = slots[f"{side}_code"].to_numpy()
        f.update({
            "outcome": OUTCOMES[np.clip(code, 0, 2)],
            "r_multiple": slots[f"{side}_r_multiple"].to_numpy(dtype=float),
            "bars_held": slots[f"{side}_bars_held"].to_numpy(),
            "hit_target": (code == 1).astype(int),
            "slippage_bps": slots[f"{side}_slippage_bps"].to_numpy(dtype=float),
            "net_r": slots[f"{side}_net_r"].to_numpy(dtype=float),
            "net_outcome": slots[f"{side}_net_outcome"].to_numpy(),
            "skip_reason": slots[f"{side}_skip_reason"].to_numpy(),
            "_code": code,
        })
        parts.append(pd.DataFrame(f))
    ds = pd.concat(parts, ignore_index=True)
    ds = ds[ds["_code"] >= 0].drop(columns="_code")  # label_setup -> None: dropped, as in build_rows
    ds["cost_r"] = ds["r_multiple"] - ds["net_r"]
    xcols = [c for c in ds.columns if c.startswith("x_")]
    ds[xcols] = ds[xcols].astype(np.float32)
    ds["timestamp"] = pd.to_datetime(ds["timestamp"])
    if ds["timestamp"].dt.tz is None:
        ds["timestamp"] = ds["timestamp"].dt.tz_localize("UTC").dt.tz_convert(NY)
    return ds.sort_values(["timestamp", "symbol", "side"]).reset_index(drop=True)


# ------------------------------------------------------------------------------------------------
# build
# ------------------------------------------------------------------------------------------------
def _prepared(symbol: str, start: date, end: date, closes) -> pd.DataFrame:
    bars = get_bars(symbol, start - timedelta(days=WARMUP_DAYS), end)
    if bars.empty:
        return bars
    return add_context_columns(prepare(bars, closes=closes))


def _symbol_task(args) -> pd.DataFrame:
    sym, start, end, closes, market, p = args
    df = _prepared(sym, start, end, closes)
    if df.empty:
        return pd.DataFrame()
    return symbol_slots(sym, df, start, end, market, p)


def build_slots(start: date, end: date, symbols: list[str], p: ScheduledParams | None = None,
                workers: int = 1, progress=None) -> pd.DataFrame:
    p = p or ScheduledParams()
    closes = session_closes(start - timedelta(days=WARMUP_DAYS), end)
    spy = _prepared(MARKET_SYMBOL, start, end, closes)
    market = market_frame(spy) if not spy.empty else None
    tasks = [(s, start, end, closes, market, p) for s in symbols]
    parts = []
    if workers <= 1:
        for t in tasks:
            if progress:
                progress(t[0])
            parts.append(_symbol_task(t))
    else:
        from concurrent.futures import ProcessPoolExecutor, as_completed

        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_symbol_task, t): t[0] for t in tasks}
            for f in as_completed(futs):
                if progress:
                    progress(futs[f])
                parts.append(f.result())
    parts = [x for x in parts if len(x)]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def build_grid_dataset(start: date, end: date, symbols: list[str], p: ScheduledParams | None = None,
                       workers: int = 1, progress=None) -> pd.DataFrame:
    slots = build_slots(start, end, symbols, p, workers, progress)
    if slots.empty:
        return slots
    return expand_sides(add_cross_sectional(slots))


__all__ = [
    "DEFAULT_COST",
    "R7_FEATURES",
    "add_cross_sectional",
    "build_grid_dataset",
    "build_slots",
    "expand_sides",
    "label_grid",
    "symbol_slots",
    "walk",
]
