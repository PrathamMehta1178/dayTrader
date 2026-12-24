"""R9 analysis: stocks in play (issue #73; hypotheses, grid and rules in exp_r9.py).

Builders (one Experiment each, so every run is logged in docs/experiments.csv):
- gap_dataset: H2, daily bars. Gap day t (|gap| in a bucket, news / no news at 09:30), entry at
  the official open of t in the gap direction (continuation) or against it (fade), stop 1 x ADR14
  from the open, exit at the close of t (market-on-close) unless stopped. Daily high/low resolve
  this exactly: one barrier and a close, so the intraday path does not matter.
- pead_dataset: H4, daily bars. Earnings gap day t (8-K Item 2.02 since the prior close, |gap| >=
  2%), entry in the gap direction at t's close (MOC) or t+1's open, exit at the close h sessions
  after t (h = 1..3); 2.5 x ATR14 stop (an open beyond it exits at the open, a touch at the stop).
- orb_dataset: H1/H3, minute bars (dev cache): ORB with the R1 cost-floor stop on every candidate
  name, rows carry fill times so the in-play subsets and the H3 portfolio can be derived from it.

All daily trades pay research.daily.DAILY_COST (5 bps per side, flat) on entry and exit. ORB pays
the intraday model (costs.DEFAULT_COST). R = planned risk per share; bps = return on position value.
Random baselines: the same rule on random later sessions of the same symbol ([t+1, t+20]).
"""

from __future__ import annotations

import zlib
from collections.abc import Callable
from datetime import date, time, timedelta
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.stats import norm

from ..config import BACKEND
from ..costs import DEFAULT_COST
from .daily import DAILY_COST
from .inplay import DEV_END, ETFS, build_scan, load_daily_full
from .report import N_BOOT, split_holdout

NY = "America/New_York"
SCAN_DIR = BACKEND / "datasets"
BASELINE_WINDOW = 20


# ---------------------------------------------------------------------------------------------
# Scanner cache
# ---------------------------------------------------------------------------------------------
def scan_path(kind: str):
    return SCAN_DIR / f"r9_scan_{kind}.parquet"


def candidate_symbols() -> list[str]:
    from .universe import load_universe

    return [s for s in load_universe() if s not in ETFS]


@lru_cache(maxsize=4)
def load_scan(kind: str) -> pd.DataFrame:
    """kind = "open" (as of 09:30, daily data only: H2/H4) or "935" (09:35 with minute bars: H1/H3)."""
    p = scan_path(kind)
    if p.exists():
        return pd.read_parquet(p)
    syms = candidate_symbols()
    if kind == "open":
        s = build_scan(syms, asof=time(9, 30), with_minutes=False)
    else:
        s = build_scan(syms, asof=time(9, 35), start=date(2024, 1, 2), with_minutes=True)
    SCAN_DIR.mkdir(parents=True, exist_ok=True)
    s.to_parquet(p)
    return s


# ---------------------------------------------------------------------------------------------
# Daily simulations
# ---------------------------------------------------------------------------------------------
def sim_open_to_close(side: str, o: float, h: float, lo: float, c: float, risk: float, slip: float) -> tuple[float, float, str]:
    """Enter at the open (plus slippage), stop `risk` from the raw open, else exit at the close.
    Returns (entry fill, exit price after slippage, exit kind 'stop' | 'close')."""
    long = side == "long"
    fill = o * (1 + slip) if long else o * (1 - slip)
    stop = o - risk if long else o + risk
    if (long and lo <= stop) or (not long and h >= stop):
        px, kind = stop, "stop"
    else:
        px, kind = c, "close"
    return fill, (px * (1 - slip) if long else px * (1 + slip)), kind


def sim_hold(
    side: str, entry_i: int, entry_kind: str, exit_i: int, risk: float, o, h, lo, c, slip: float
) -> tuple[float, float, int, str] | str:
    """Multi-day hold. entry_kind 'close' (MOC at c[entry_i]) or 'open' (o[entry_i]); exit at the close
    of exit_i unless stopped: a later open beyond the stop exits at that open, a touch at the stop.
    Returns (fill, exit price after slippage, exit index, exit kind) or a skip reason."""
    n = len(c)
    if entry_i >= n:
        return "no_next_bar"
    long = side == "long"
    raw = c[entry_i] if entry_kind == "close" else o[entry_i]
    fill = raw * (1 + slip) if long else raw * (1 - slip)
    stop = raw - risk if long else raw + risk
    adv = (lambda px: px * (1 - slip)) if long else (lambda px: px * (1 + slip))
    last = min(exit_i, n - 1)
    first = entry_i + 1 if entry_kind == "close" else entry_i
    for j in range(first, last + 1):
        if j > entry_i and ((long and o[j] <= stop) or (not long and o[j] >= stop)):
            return fill, adv(o[j]), j, "open"
        if (long and lo[j] <= stop) or (not long and h[j] >= stop):
            return fill, adv(stop), j, "stop"
    return fill, adv(c[last]), last, "close"


def _pnl(side: str, fill: float, px: float) -> float:
    return (px - fill) if side == "long" else (fill - px)


def _period_mask(days: pd.Series, start: date, end: date) -> np.ndarray:
    d = pd.to_datetime(days).dt.date
    return ((d >= start) & (d <= end)).to_numpy()


def gap_bucket_mask(gap_abs: pd.Series, lo: float, hi: float | None) -> np.ndarray:
    m = gap_abs >= lo
    if hi is not None:
        m &= gap_abs < hi
    return m.to_numpy()


def _minute_ohlc(sym: str, day: pd.Timestamp, frm: time) -> tuple[float, float, float] | None:
    """(open of the first bar starting at/after `frm`, high and low of the bars from there on)."""
    from ..data.historical import get_bars

    b = get_bars(sym, day.date(), day.date())
    b = b[b.index.time >= frm] if len(b) else b
    if b.empty:
        return None
    return float(b["open"].iat[0]), float(b["high"].max()), float(b["low"].min())


def gap_dataset(
    mode: str, news: str, bucket: tuple[float, float | None], start: date, end: date,
    stop_adr: float = 1.0, draws: int = 3, scan: pd.DataFrame | None = None, frames: dict | None = None,
    entry_minute: time | None = None,
) -> pd.DataFrame:
    """entry_minute (H2 execution check, minute bars only): enter at the open of the first 1-min bar
    starting at that time instead of the official open; the stop is checked on the bars from there on;
    exit at the official close."""
    """H2 rows. mode 'cont' | 'fade'; news 'news' (8-K in the 18 h before 09:30) | 'nonews' | 'any'."""
    scan = load_scan("open") if scan is None else scan
    # adr_pct > 0: data guard added after the first run (SMCI's 2018-09..2020-01 OTC period has flat
    # bars, ADR 0, so a 1-ADR stop is zero risk and R is infinite; one row, in two unpicked cells)
    s = scan[_period_mask(scan["day"], start, end) & (scan["adr_pct"] > 0) & gap_bucket_mask(scan["gap_pct"].abs(), *bucket)]
    if news == "news":
        s = s[s["news_8k"] >= 1]
    elif news == "nonews":
        s = s[s["news_8k"] == 0]
    slip = DAILY_COST.slippage_bps(None) / 1e4
    rows = []
    for sym, g in s.groupby("symbol"):
        df = (frames or {}).get(sym)
        df = load_daily_full(sym) if df is None else df
        o, h, lo, c = (df[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close"))
        pos = df.index.get_indexer(pd.DatetimeIndex(g["day"]))
        rng = np.random.default_rng(zlib.crc32(f"{sym}{mode}{news}{bucket}".encode()))
        if entry_minute is not None:
            o, h, lo = o.copy(), h.copy(), lo.copy()
            need = set(pos[pos >= 0])
            need |= {j for i in need for j in range(i + 1, min(i + BASELINE_WINDOW, len(df) - 1) + 1)}
            for j in need:
                m = _minute_ohlc(sym, df.index[j], entry_minute)
                o[j], h[j], lo[j] = m if m is not None else (np.nan, np.nan, np.nan)
        for (_, r), i in zip(g.iterrows(), pos):
            if i < 0 or not np.isfinite(o[i]):
                continue
            up = r["gap_pct"] > 0
            side = ("long" if up else "short") if mode == "cont" else ("short" if up else "long")
            risk = stop_adr * r["adr_pct"] / 100 * r["prev_close"]
            fill, px, kind = sim_open_to_close(side, o[i], h[i], lo[i], c[i], risk, slip)
            gfill, gpx, _ = sim_open_to_close(side, o[i], h[i], lo[i], c[i], risk, 0.0)
            net, gross = _pnl(side, fill, px), _pnl(side, gfill, gpx)
            # baseline: same rule on random later sessions of the same symbol
            b_r, b_bps = [], []
            hi_i = min(i + BASELINE_WINDOW, len(df) - 1)
            if hi_i > i:
                for j in rng.integers(i + 1, hi_i + 1, size=draws):
                    if not np.isfinite(o[j]):
                        continue
                    rk = risk / o[i] * o[j]
                    bf, bp, _ = sim_open_to_close(side, o[j], h[j], lo[j], c[j], rk, slip)
                    b_r.append(_pnl(side, bf, bp) / rk)
                    b_bps.append(_pnl(side, bf, bp) / bf * 1e4)
            day = df.index[i]
            rows.append({
                "symbol": sym, "strategy": f"gap_{mode}", "side": side,
                "timestamp": pd.Timestamp(day.date().isoformat() + " 09:30", tz=NY),
                "gap_pct": r["gap_pct"], "gap_adr": r["gap_adr"], "news_8k": r["news_8k"], "earn_8k": r["earn_8k"],
                "entry": fill, "stop": (o[i] - risk) if side == "long" else (o[i] + risk), "risk": risk,
                "entry_day": day, "entry_kind": "open", "exit_day": day, "exit_kind": kind, "exit_price": px,
                "days_held": 0, "net_r": net / risk, "r_multiple": gross / risk, "cost_r": (gross - net) / risk,
                "net_outcome": kind, "skip_reason": None,
                "gross_bps": gross / gfill * 1e4, "net_bps": net / fill * 1e4, "cost_bps": gross / gfill * 1e4 - net / fill * 1e4,
                "baseline_net_r": float(np.mean(b_r)) if b_r else np.nan,
                "baseline_net_bps": float(np.mean(b_bps)) if b_bps else np.nan,
            })
    return _sorted(pd.DataFrame(rows))


def pead_dataset(
    entry: str, hold: int, start: date, end: date, min_gap: float = 2.0, stop_atr: float = 2.5,
    draws: int = 3, scan: pd.DataFrame | None = None, frames: dict | None = None,
) -> pd.DataFrame:
    """H4 rows. entry 'moc' (close of the gap day) | 'open' (next open); exit at the close `hold`
    sessions after the gap day."""
    from ..strategies.daily_swing import prepare_daily

    scan = load_scan("open") if scan is None else scan
    s = scan[_period_mask(scan["day"], start, end) & scan["earn_8k"].astype(bool) & (scan["gap_pct"].abs() >= min_gap)]
    slip = DAILY_COST.slippage_bps(None) / 1e4
    kind_in = "close" if entry == "moc" else "open"
    rows = []
    for sym, g in s.groupby("symbol"):
        df = (frames or {}).get(sym)
        df = prepare_daily(load_daily_full(sym)) if df is None else df
        if "atr14" not in df:
            df = prepare_daily(df)
        o, h, lo, c = (df[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close"))
        atr = df["atr14"].to_numpy(dtype=float)
        pos = df.index.get_indexer(pd.DatetimeIndex(g["day"]))
        rng = np.random.default_rng(zlib.crc32(f"{sym}{entry}{hold}".encode()))

        def one(i: int, side: str, risk: float, sl: float):
            ei = i if entry == "moc" else i + 1
            return sim_hold(side, ei, kind_in, i + hold, risk, o, h, lo, c, sl)

        for (_, r), i in zip(g.iterrows(), pos):
            if i < 0 or not np.isfinite(atr[i]):
                continue
            side = "long" if r["gap_pct"] > 0 else "short"
            risk = stop_atr * atr[i]
            net = one(i, side, risk, slip)
            if isinstance(net, str):
                continue
            gross = one(i, side, risk, 0.0)
            fill, px, xi, kind = net
            gfill, gpx = gross[0], gross[1]
            b_r, b_bps = [], []
            hi_i = min(i + BASELINE_WINDOW, len(df) - 2 - hold)
            if hi_i > i:
                for j in rng.integers(i + 1, hi_i + 1, size=draws):
                    if not np.isfinite(atr[j]):
                        continue
                    rk = stop_atr * atr[j]
                    b = one(int(j), side, rk, slip)
                    if not isinstance(b, str):
                        b_r.append(_pnl(side, b[0], b[1]) / rk)
                        b_bps.append(_pnl(side, b[0], b[1]) / b[0] * 1e4)
            ei = i if entry == "moc" else i + 1
            if ei >= len(df):
                continue
            n_, g_ = _pnl(side, fill, px), _pnl(side, gfill, gpx)
            rows.append({
                "symbol": sym, "strategy": f"pead_{entry}_{hold}d", "side": side,
                "timestamp": pd.Timestamp(df.index[i].date().isoformat() + " 16:00", tz=NY),
                "gap_pct": r["gap_pct"], "gap_adr": r["gap_adr"],
                "entry": fill, "stop": (fill - risk) if side == "long" else (fill + risk), "risk": risk,
                "entry_day": df.index[ei], "entry_kind": kind_in, "exit_day": df.index[xi], "exit_kind": kind,
                "exit_price": px, "days_held": xi - ei, "net_r": n_ / risk, "r_multiple": g_ / risk,
                "cost_r": (g_ - n_) / risk, "net_outcome": kind, "skip_reason": None,
                "gross_bps": g_ / gfill * 1e4, "net_bps": n_ / fill * 1e4, "cost_bps": g_ / gfill * 1e4 - n_ / fill * 1e4,
                "baseline_net_r": float(np.mean(b_r)) if b_r else np.nan,
                "baseline_net_bps": float(np.mean(b_bps)) if b_bps else np.nan,
            })
    return _sorted(pd.DataFrame(rows))


def _sorted(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    return df.sort_values(["timestamp", "symbol", "strategy"]).reset_index(drop=True)


# ---------------------------------------------------------------------------------------------
# ORB on minute bars (H1 / H3)
# ---------------------------------------------------------------------------------------------
def orb_strategies():
    from ..strategies import OpeningRangeBreakout
    from ..strategies.stops import StopParams, WiderStops

    return [WiderStops(OpeningRangeBreakout(), StopParams(max_cost_r=0.05, target="scale"))]


def _orb_symbol(args) -> list[dict]:
    from ..backtest import simulate_fill
    from ..ml.dataset import _prepared, build_rows

    sym, start, end, closes, market, draws = args
    df = _prepared(sym, start, end, closes)
    if df.empty:
        return []
    strats = orb_strategies()
    rows = build_rows(sym, df, start, market, strats, DEFAULT_COST, draws, seed=zlib.crc32(sym.encode()))
    fills = {}
    for s in strats[0].scan(df, sym, start=pd.Timestamp(start, tz=NY)):
        f = simulate_fill(s, df, slippage_bps=DEFAULT_COST.slippage_bps(s.features.get("atr_pct")))
        if not isinstance(f, str):
            fills[(s.timestamp, s.side)] = f
    for r in rows:
        f = fills.get((r["timestamp"], r["side"]))
        if f is not None:
            r |= {"entry_time": f.entry_time, "fill_price": f.entry_price, "exit_time": f.exit_time,
                  "exit_price": f.exit_price, "fill_outcome": f.outcome, "bars_held_fill": f.bars_held}
    return [r for r in rows if end >= r["timestamp"].date()]


def orb_dataset(start: date, end: date, symbols: list[str], workers: int = 2, draws: int = 3, progress=None) -> pd.DataFrame:
    from ..data.calendar import session_closes
    from ..ml.dataset import MARKET_SYMBOL, WARMUP_DAYS, _prepared
    from ..ml.features import market_frame

    closes = session_closes(start - timedelta(days=WARMUP_DAYS), end)
    spy = _prepared(MARKET_SYMBOL, start, end, closes)
    market = market_frame(spy) if not spy.empty else None
    tasks = [(s, start, end, closes, market, draws) for s in symbols]
    rows: list[dict] = []
    if workers <= 1:
        for t in tasks:
            rows.extend(_orb_symbol(t))
            if progress:
                progress(t[0])
    else:
        from concurrent.futures import ProcessPoolExecutor, as_completed

        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_orb_symbol, t): t[0] for t in tasks}
            for f in as_completed(futs):
                rows.extend(f.result())
                if progress:
                    progress(futs[f])
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    risk_frac = (out["entry"] - out["stop"]).abs() / out["entry"]
    out["gross_bps"] = out["r_multiple"] * risk_frac * 1e4
    out["net_bps"] = out["net_r"] * risk_frac * 1e4
    out["cost_bps"] = out["cost_r"] * risk_frac * 1e4
    out["day"] = pd.to_datetime(out["timestamp"]).dt.tz_convert(NY).dt.normalize()
    return out.sort_values(["timestamp", "symbol", "strategy"]).reset_index(drop=True)


def join_scan(orb: pd.DataFrame, scan: pd.DataFrame) -> pd.DataFrame:
    cols = ["symbol", "day", "gap_pct", "gap_adr", "relvol5", "news_8k", "earn_8k", "news_alp", "earn_alp", "earn", "score", "rank"]
    s = scan[cols].copy()
    s["day"] = pd.to_datetime(s["day"]).dt.tz_convert(NY).dt.normalize()
    return orb.merge(s, on=["symbol", "day"], how="left")


def inplay_mask(df: pd.DataFrame, news: str) -> np.ndarray:
    """H1 in-play rule: |gap| >= 2% AND relvol5 >= 2 AND (news: 8-K | alpaca headline | none)."""
    m = (df["gap_pct"].abs() >= 2.0) & (df["relvol5"] >= 2.0)
    if news == "8k":
        m &= df["news_8k"] >= 1
    elif news == "alpaca":
        m &= df["news_alp"] >= 1
    return m.fillna(False).to_numpy()


def first_k_per_day(df: pd.DataFrame, k: int = 3) -> pd.DataFrame:
    """First k fillable trades per day in signal-time order (same minute: higher scanner score first)."""
    t = df[df["net_r"].notna()].copy()
    t["_neg_score"] = -t["score"].fillna(-np.inf)
    t = t.sort_values(["timestamp", "_neg_score", "symbol"])
    t = t.groupby(t["day"]).head(k)
    return t.drop(columns="_neg_score").sort_values(["timestamp", "symbol"]).reset_index(drop=True)


def portfolio_topk(rows: pd.DataFrame, k: int = 3) -> tuple[pd.DataFrame, dict]:
    """The H3 portfolio backtest: backtest._simulate_portfolio with BacktestConfig(max_trades_per_day=k)."""
    from types import SimpleNamespace

    from ..backtest import BacktestConfig, _simulate_portfolio, compute_metrics, fixed_fractional_sizer

    cfg = BacktestConfig(max_trades_per_day=k, max_open_positions=k).resolved()
    fills = []
    for r in rows[rows["entry_time"].notna()].itertuples():
        setup = SimpleNamespace(symbol=r.symbol, strategy=r.strategy, side=r.side, timestamp=r.timestamp, stop=r.stop, target=r.target)
        filled = SimpleNamespace(entry=r.fill_price, risk_per_share=abs(r.fill_price - r.stop))
        sign = 1.0 if r.side == "long" else -1.0
        f = SimpleNamespace(
            setup=setup, filled=filled, entry_time=r.entry_time, entry_price=r.fill_price, exit_time=r.exit_time,
            exit_price=r.exit_price, outcome=r.fill_outcome, bars_held=r.bars_held_fill,
            risk_per_share=filled.risk_per_share, pnl_per_share=(r.exit_price - r.fill_price) * sign,
        )
        fills.append((setup, f))
    score = {(r.symbol, r.timestamp): r.score for r in rows.itertuples()}
    trades, skipped = _simulate_portfolio(fills, cfg, lambda s: score.get((s.symbol, s.timestamp), np.nan), -np.inf, fixed_fractional_sizer(cfg.risk_per_trade_pct))
    n_days = rows["day"].nunique()
    return trades, compute_metrics(trades, cfg.initial_equity, n_days) | {"skipped": dict(skipped)}


# ---------------------------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------------------------
def _days(ds: pd.DataFrame) -> np.ndarray:
    return pd.to_datetime(ds["timestamp"]).dt.tz_convert(NY).dt.date.to_numpy()


def boot(values: np.ndarray, clusters: np.ndarray, n_boot: int = N_BOOT, seed: int = 0) -> dict:
    """Mean with a cluster bootstrap: 95% percentile CI and the bootstrap standard error."""
    m = np.isfinite(values)
    v, c = values[m], clusters[m]
    if len(v) < 2:
        return {"n": int(len(v)), "avg": float(v.mean()) if len(v) else np.nan, "lo": np.nan, "hi": np.nan, "se": np.nan}
    uniq, inv = np.unique(c, return_inverse=True)
    sums, counts = np.bincount(inv, weights=v), np.bincount(inv)
    idx = np.random.default_rng(seed).integers(0, len(uniq), size=(n_boot, len(uniq)))
    means = sums[idx].sum(1) / counts[idx].sum(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"n": int(len(v)), "avg": float(v.mean()), "lo": float(lo), "hi": float(hi), "se": float(means.std(ddof=1))}


def z_adjusted(n_configs: int, alpha: float = 0.05) -> float:
    """Two-sided Bonferroni critical value for n_configs tests."""
    return float(norm.ppf(1 - alpha / (2 * max(n_configs, 1))))


def describe(ds: pd.DataFrame, n_configs: int, market: bool = False) -> dict:
    ds, _ = split_holdout(ds)
    t = ds[ds["net_r"].notna()] if len(ds) else ds
    if t.empty:
        return {"trades": 0}
    days = _days(t)
    r = boot(t["net_r"].to_numpy(float), days)
    b = boot(t["net_bps"].to_numpy(float), days)
    z = z_adjusted(n_configs)
    ts = pd.to_datetime(t["timestamp"]).dt.tz_convert(NY)
    month = ts.dt.strftime("%Y-%m")
    by_m = t.groupby(month.to_numpy())["net_r"].mean()
    half = ts.dt.year.astype(str) + "H" + np.where(ts.dt.month <= 6, "1", "2")
    by_h = t.groupby(half.to_numpy())["net_r"].mean()
    d = {
        "trades": len(t), "days": int(len(np.unique(days))), "net_r": r, "net_bps": b,
        "gross_bps": float(t["gross_bps"].mean()), "cost_bps": float(t["cost_bps"].mean()),
        "gross_r": float(t["r_multiple"].mean()), "cost_r": float(t["cost_r"].mean()),
        "adj_lo_r": r["avg"] - z * r["se"], "z_adj": z,
        "months": f"{int((by_m > 0).sum())}/{len(by_m)}", "halves": f"{int((by_h > 0).sum())}/{len(by_h)}",
        "halves_detail": by_h.round(3).to_dict(),
    }
    if "baseline_net_r" in t:
        d["edge_r"] = boot((t["net_r"] - t["baseline_net_r"]).to_numpy(float), days)
    if "baseline_net_r" in t and "baseline_net_bps" not in t:  # intraday rows: same stop fraction as the setup
        t = t.assign(baseline_net_bps=t["baseline_net_r"] * (t["entry"] - t["stop"]).abs() / t["entry"] * 1e4)
    if "baseline_net_bps" in t:
        d["edge_bps"] = boot((t["net_bps"] - t["baseline_net_bps"]).to_numpy(float), days)
    if market and "excess_beta_bps" in t:
        from .r6b import _weeks

        d["mkt_bps"] = float(t["mkt_bps"].mean())
        d["excess_bps"] = boot(t["excess_beta_bps"].to_numpy(float), _weeks(t))
        d["excess_r"] = boot(t["excess_r"].to_numpy(float), _weeks(t))
    return d


def passes_bar(d: dict) -> bool:
    """docs/RESEARCH.md success criteria (net >= +0.10R, CI > 0, >= 300 trades, 2/3 months, all
    half-years) plus the multiple-testing-adjusted lower bound > 0."""
    if d.get("trades", 0) < 300:
        return False
    pos, tot = (int(x) for x in d["months"].split("/"))
    hp, ht = (int(x) for x in d["halves"].split("/"))
    return (
        d["net_r"]["avg"] >= 0.10 and d["net_r"]["lo"] > 0 and d["adj_lo_r"] > 0
        and pos >= 2 / 3 * tot and hp == ht
    )


def add_market(ds: pd.DataFrame, minute: bool) -> pd.DataFrame:
    """Same-window SPY return and causal beta (research/r6b.py) for daily-bar rows."""
    from .r6b import _minute_loader, add_market_returns

    if ds.empty:
        return ds
    syms = sorted(set(ds["symbol"]) | {"SPY"})
    frames = {s: load_daily_full(s) for s in syms}
    return add_market_returns(ds, frames, minute_loader=_minute_loader() if minute else None)


# ---------------------------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------------------------
def _ci(b: dict, fmt: str = "{:+.3f}") -> str:
    if not b or not np.isfinite(b.get("avg", np.nan)):
        return "n/a"
    if not np.isfinite(b.get("lo", np.nan)):
        return fmt.format(b["avg"])
    return f"{fmt.format(b['avg'])} [{fmt.format(b['lo'])}, {fmt.format(b['hi'])}]"


def row_md(label: str, d: dict, market: bool = False) -> str:
    if not d.get("trades"):
        return f"| {label} | 0 |" + " |" * (9 if market else 8)
    cells = [
        label, f"{d['trades']:,}", _ci(d["net_r"]), f"{d['adj_lo_r']:+.3f}",
        f"{d['gross_bps']:+.1f} / {d['cost_bps']:.1f} / {d['net_bps']['avg']:+.1f}",
        _ci(d.get("edge_bps", {}), "{:+.1f}"),
    ]
    if market:
        cells.append(_ci(d.get("excess_bps", {}), "{:+.1f}") + (f" (SPY {d['mkt_bps']:+.1f})" if "mkt_bps" in d else ""))
    cells += [d["months"], d["halves"], "yes" if passes_bar(d) else "no"]
    return "| " + " | ".join(cells) + " |"


def header_md(market: bool = False) -> str:
    cols = ["config", "trades", "net R [95% CI, day]", "adj. lo R", "bps gross / cost / net", "edge vs random bps [CI]"]
    if market:
        cols.append("beta-adj excess vs SPY bps [CI, week]")
    cols += ["months +", "half-years +", "bar"]
    return "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols)


# ---------------------------------------------------------------------------------------------
# Runner (`daytrader research r9 <stage>`)
# ---------------------------------------------------------------------------------------------
def _run_logged(name: str, workers: int, progress=None, log: bool = True) -> pd.DataFrame:
    """Build or load an experiment's dataset through the harness; `log` appends the standard row to
    docs/experiments.csv (off when a stage only re-reads discovery results it already logged)."""
    from .experiments import REGISTRY, load_or_build
    from .experiments import run as run_experiment

    if progress:
        progress(f"{name}: building / loading")
    if not log:
        return load_or_build(REGISTRY[name], workers=workers)
    _, ds, _ = run_experiment(name, workers=workers)
    return ds


def run_stage(stage: str, workers: int = 2, progress: Callable[[str], None] | None = None, log: bool = True) -> str:
    """Run (or, with log=False, only re-summarize from the cached datasets) the R9 stages."""
    from . import exp_r9 as X

    n = X.N_CONFIGS
    md: list[str] = [f"Configs tried in R9 (pre-registered, all counted): {n}; Bonferroni z = {z_adjusted(n):.2f}", ""]
    stages = ["discovery", "check", "confirm"] if stage == "all" else [stage]
    if progress:
        progress("scanner tables")
    load_scan("open")
    disc: dict[str, dict] = {}
    for st in stages:
        if st == "discovery" or not disc:
            for key in list(X.H2_CELLS) + list(X.H4_CELLS):
                ds = _run_logged(X.exp_name(key, "discovery"), workers, progress, log=log and st == "discovery")
                disc[key] = describe(add_market(ds, minute=False), n, market=True)
        if st == "discovery":
            md += ["### H2 discovery (2016-2021, daily bars, all 12 cells)", "", header_md(True)]
            md += [row_md(k, disc[k], True) for k in X.H2_CELLS]
            md += ["", "### H4 discovery (2016-2021, daily bars, all 6 cells)", "", header_md(True)]
            md += [row_md(k, disc[k], True) for k in X.H4_CELLS]
            md += ["", f"Selected for check/confirmation (rule in exp_r9.py): H2 {X.select(disc, X.H2_CELLS)}, H4 {X.select(disc, X.H4_CELLS)}", ""]
        elif st in ("check", "confirm"):
            title = "check (2022-2023)" if st == "check" else "confirmation (dev 2024-01..2026-09)"
            md += [f"### {title}: frozen discovery picks", "", header_md(True)]
            for hyp, cells in (("H2", X.H2_CELLS), ("H4", X.H4_CELLS)):
                key = X.select(disc, cells)
                if key is None:
                    md.append(f"| {hyp}: no eligible cell | |")
                    continue
                ds = _run_logged(X.exp_name(key, st), workers, progress, log=log)
                md.append(row_md(f"{hyp} {key}", describe(add_market(ds, minute=(st == "confirm")), n, market=True), True))
            md.append("")
            h2 = X.select(disc, X.H2_CELLS)
            if st == "confirm" and h2 is not None and X.passed_check(h2):
                ds = _run_logged(X.H2X_NAME, workers, progress, log=log)
                md += ["H2 execution check (pre-registered, runs because the H2 pick passed check): entry at the 09:31 bar open", "",
                       header_md(True), row_md(f"H2x {h2} 09:31 entry", describe(add_market(ds, minute=True), n, market=True), True), ""]
            if st == "confirm":
                md += run_minute(workers, progress, n, log)
    return "\n".join(md)


def run_minute(workers: int, progress, n: int, log: bool = True) -> list[str]:
    """H1 and H3 on the dev minute cache."""
    from . import exp_r9 as X

    md = ["### H1 / H3: ORB (R1 cost-floor stop) on dev minute bars", "", header_md(False)]
    for name, label in X.MINUTE_EXPERIMENTS:
        ds = _run_logged(name, workers, progress, log=log)
        md.append(row_md(label, describe(ds, n)))
    top = _run_logged(X.H3_NAME, workers, progress, log=False)
    trades, m = portfolio_topk(top, 3)
    md += ["", f"H3 portfolio (backtest._simulate_portfolio, BacktestConfig(max_trades_per_day=3, max_open_positions=3)): "
           f"{m['trades']} trades, avg R {m['avg_r']:+.3f}, win {m['win_rate']:.0%}, return {m['total_return_pct']:+.1f}%, "
           f"max DD {m['max_drawdown_pct']:.1f}%, skipped {m['skipped']}", ""]
    return md
