"""R11 runner: linked-stock signals (steps A-D), the check and confirmation looks, and the pairs test.

The rules are pre-registered in research/exp_r11.py; this file only executes them. Run one stage at a
time with `daytrader research r11 --stage a|b|d|check|confirm|pairs`, or `--stage all`, which stops at
the gates. A stage recomputes the earlier stages it needs without logging them again.

Periods: a target window must end inside its period, a basket is flat on the last session of its
period, and panel.load_snapshot refuses anything on or after 2026-10-01.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import numpy as np
import pandas as pd

from . import exp_r11 as X
from .links import build_formations, ols_residual, pairs_backtest, pca_gap, peer_data, peer_signals, random_peers
from .panel import (KNOWN_BREAKS, MARKET, PRICE_COLS, Wide, build_wide, check_no_holdout, ensure_beta, load_snapshot, rank_cs,
                    repair_breaks, residual, session_closes)
from .portfolio import Book, deflated_sharpe, describe, rolling_basket, slippage_matrix
from .r10 import _log_ic, hedged, holm, ic_stats, load_earnings, md_table
from .signals import compute

warnings.filterwarnings("ignore", message="Mean of empty slice", category=RuntimeWarning)

R10_REV5D_IC, R10_TOL = 0.0140, 0.0002
SHUFFLE_MAX, SHUFFLE_SEED, SHUFFLE_DRAWS = 0.001, 11, 20  # exp_r11 amendment 1
MAX_BELIEVABLE_SHARPE = 2.0


class GateClosed(RuntimeError):
    """A stage was asked to run although the pre-registered gate before it is closed."""


# ------------------------------------------------------------------------------------------------
# data
# ------------------------------------------------------------------------------------------------
def apply_dividends(w: Wide, factor: np.ndarray) -> None:
    """Multiply every price by its cumulated dividend factor, in place. `factor` is (D, N + 1), SPY last."""
    factor = np.asarray(factor, float)
    if factor.shape != (w.D, w.N + 1):
        raise ValueError(f"dividend factor has shape {factor.shape}, expected {(w.D, w.N + 1)}")
    if not (np.isfinite(factor).all() and (factor > 0).all()):
        raise ValueError("dividend factor must be finite and positive everywhere")
    if "beta" in w.f:
        raise RuntimeError("apply dividends before beta is computed")
    for col in PRICE_COLS:
        w.f[col] = w.f[col] * factor[:, :-1]
        w.spy[col] = w.spy[col] * factor[:, -1]


def neutralise(w: Wide, factor: np.ndarray, events=X.NEUTRAL_DAYS) -> np.ndarray:
    """exp_r11 amendment 2: rescale `factor` from each event day on so that the day's close-to-close
    total return is zero. Call before apply_dividends."""
    out = np.array(factor, float)
    for sym, day in sorted(events):
        i, j = int(np.searchsorted(w.days, date.fromisoformat(day))), w.syms.index(sym)
        c = w.f["close"][:, j]
        if not (w.days[i] == date.fromisoformat(day) and np.isfinite(c[i - 1:i + 1]).all()):
            raise ValueError(f"cannot neutralise {sym} {day}: no close on that day or the one before")
        out[i:, j] *= (c[i - 1] / c[i]) / (out[i, j] / out[i - 1, j])
    return out


def forward_target(w: Wide, h: str) -> np.ndarray:
    """Residual of close_{d+h} / close_d - 1 (beta of day d, SPY, leave-one-out sector mean)."""
    k = X.HORIZONS[h]
    c, sc = w.f["close"], w.spy["close"]
    with np.errstate(invalid="ignore", divide="ignore"):
        r = w.shift(c, -k) / c - 1
        rm = np.r_[sc[k:], np.full(k, np.nan)] / sc - 1
    return residual(r, rm, ensure_beta(w), w.member, w.sector)


def build_state(w: Wide, ev: pd.DataFrame | None, names: Sequence[str] = X.SIGNALS, progress=lambda m: None) -> dict:
    """Signals and targets from a price panel (dividends already applied)."""
    check_no_holdout(w.days)
    ensure_beta(w)
    P: dict = {"w": w, "ev": ev, "sigs": {}}
    peer_names = [n for n in names if n in X.PEER_SIGNALS]
    if peer_names:
        P["fm"] = build_formations(w)
        P["peer_data"] = peer_data(w, P["fm"], ev)
        P["sigs"].update(peer_signals(P["peer_data"], P["fm"].peers, peer_names))
        progress(f"{len(P['fm'].days)} formations; peer signals done")
    if "pcagap" in names:
        P["sigs"]["pcagap"] = rank_cs(pca_gap(w, P["fm"].days if "fm" in P else build_formations(w).days), w.member)
        progress("PCA s-scores done")
    if "rev5d" in names:
        P["sigs"].update(compute(w, "close", ["rev5d"]))
    P["ys"] = {h: forward_target(w, h) for h in X.HORIZONS}
    return P


def prepare(dividends: bool = True, names: Sequence[str] = X.SIGNALS, progress=print) -> dict:
    progress("loading snapshot")
    known = KNOWN_BREAKS | X.EXTRA_BREAKS if dividends else KNOWN_BREAKS  # R10's data for the comparisons
    snap = load_snapshot()
    if dividends:
        bad = pd.MultiIndex.from_frame(snap[["symbol", "day"]]).isin([(s, pd.Timestamp(d)) for s, d in X.BAD_ROWS])
        if bad.sum() != len(X.BAD_ROWS):
            raise RuntimeError("a BAD_ROWS entry is not in the snapshot")
        snap = snap[~bad]
    snap, breaks = repair_breaks(snap, known)
    if len(breaks) != len(known):
        raise RuntimeError(f"breaks not found in the snapshot: {sorted(known - {b[:2] for b in breaks})}")
    w = build_wide(snap, session_closes())
    del snap
    if dividends:
        from ..data.daily import dividend_factor

        apply_dividends(w, neutralise(w, dividend_factor([*w.syms, MARKET], list(w.days))))
    ensure_beta(w)
    ev, cov = load_earnings(w)
    progress(f"{w.D} sessions x {w.N} symbols; dividends {'on' if dividends else 'off'}; EDGAR {cov}")
    P = build_state(w, ev, names, progress)
    P.update({"dividends": dividends, "edgar": cov, "breaks": breaks})
    return P


def period_days(w: Wide, period: str, h: str) -> np.ndarray:
    """Decision-day indices in `period` whose whole target window also lies in it."""
    a, b = (date.fromisoformat(x) for x in X.PERIODS[period])
    k = X.HORIZONS[h]
    idx = np.flatnonzero((w.days >= a) & (w.days <= b))
    return idx[(idx + k < w.D) & (w.days[np.minimum(idx + k, w.D - 1)] <= b)]


def book_span(w: Wide, period: str) -> tuple[int, int]:
    """First and last session index of a basket or pairs run (discovery starts at BASKET_START)."""
    a, b = (date.fromisoformat(x) for x in X.PERIODS[period])
    if period == "discovery":
        a = max(a, date.fromisoformat(X.BASKET_START))
    idx = np.flatnonzero((w.days >= a) & (w.days <= b))
    if len(idx) < 2:
        raise ValueError(f"no sessions in {period}")
    return int(idx[0]), int(idx[-1])


# ------------------------------------------------------------------------------------------------
# step A
# ------------------------------------------------------------------------------------------------
def cell_stats(P: dict, sig: np.ndarray, h: str, period: str = "discovery") -> dict:
    return ic_stats(sig, P["ys"][h], P["w"], period_days(P["w"], period, h), X.HORIZONS[h] + 5)


def step_a(P: dict, log: bool = True) -> pd.DataFrame:
    df = pd.DataFrame([{"signal": s, "horizon": h, **cell_stats(P, P["sigs"][s], h)} for s, h in X.cells()])
    df["holm_p"] = holm(df["p_one"].to_numpy())
    df["survives"] = df["holm_p"] < X.HOLM_ALPHA
    if log:
        for r in df.itertuples():
            _log_ic(f"r11-A-{r.signal}-{r.horizon}", "discovery", r._asdict(),
                    f"R11 step A cell (units: Spearman IC, not R); NW t={r.t:+.2f}, Holm p={r.holm_p:.3g}, "
                    f"decile spread {r.spread_bps:+.2f} bps, survives={r.survives}")
    return df


# ------------------------------------------------------------------------------------------------
# step B
# ------------------------------------------------------------------------------------------------
class FastIC:
    """Mean daily Spearman IC against one fixed target: the mean of r10.daily_ic's `ic` column, with
    the target sorted once instead of once per draw."""

    def __init__(self, y: np.ndarray, min_names: int = X.MIN_NAMES):
        self.min_names = min_names
        self.ok = np.isfinite(y)
        self.order, self.svals = self._sort(y)

    @staticmethod
    def _sort(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        o = np.argsort(a, axis=1, kind="stable")  # NaN last
        return o, np.take_along_axis(a, o, 1)

    @staticmethod
    def _ranks(order: np.ndarray, svals: np.ndarray, ok: np.ndarray) -> np.ndarray:
        """Average ranks among the `ok` cells of each row; 0 elsewhere."""
        m = np.take_along_axis(ok, order, 1)
        c = np.cumsum(m, 1) * m
        new = np.ones(svals.shape, bool)
        new[:, 1:] = svals[:, 1:] != svals[:, :-1]
        g = np.cumsum(new.ravel()) - 1
        tot = np.bincount(g, weights=c.ravel())
        cnt = np.bincount(g, weights=m.ravel())
        out = np.empty(svals.shape)
        np.put_along_axis(out, order, (tot / np.maximum(cnt, 1))[g].reshape(svals.shape) * m, 1)
        return out

    def mean(self, sig: np.ndarray) -> float:
        ok = self.ok & np.isfinite(sig)
        n = ok.sum(1)
        rs = self._ranks(*self._sort(sig), ok)
        rt = self._ranks(self.order, self.svals, ok)
        mid = (n[:, None] + 1) / 2 * ok
        rs, rt = rs - mid, rt - mid
        with np.errstate(invalid="ignore", divide="ignore"):
            ic = (rs * rt).sum(1) / np.sqrt((rs * rs).sum(1) * (rt * rt).sum(1))
        ic = ic[(n >= self.min_names) & np.isfinite(ic)]
        return float(ic.mean()) if len(ic) else float("nan")


def random_peer_ics(P: dict, cells: list[tuple[str, str]], draws: int = X.RANDOM_DRAWS, seed: int = X.RANDOM_SEED,
                    workers: int = 3) -> np.ndarray:
    """(draws, cells) mean discovery ICs with random same-sector peers, through links.peer_signals."""
    w, fm = P["w"], P["fm"]
    names = [s for s in X.PEER_SIGNALS if s in {c[0] for c in cells}]
    days = {h: period_days(w, "discovery", h) for h in {c[1] for c in cells}}
    # before the first formation every peer signal is NaN, so those days carry no IC
    days = {h: d[fm.fidx[d] >= 0] for h, d in days.items()}
    allday = np.unique(np.concatenate(list(days.values())))
    sub = P["peer_data"].rows(allday)
    where = {h: np.searchsorted(allday, d) for h, d in days.items()}
    fast = {h: FastIC(P["ys"][h][d]) for h, d in days.items()}
    n_forms = int(fm.fidx[allday].max()) + 1

    def one(rng: np.random.Generator) -> list[float]:
        sigs = peer_signals(sub, random_peers(w, fm, rng, n_forms), names)
        return [fast[h].mean(sigs[s][where[h]]) for s, h in cells]

    with ThreadPoolExecutor(max(1, min(workers, 3))) as ex:  # one independent stream per draw
        return np.array(list(ex.map(one, np.random.default_rng(seed).spawn(draws))))


def step_b(P: dict, A: pd.DataFrame, log: bool = True, draws: int = X.RANDOM_DRAWS) -> pd.DataFrame:
    """One row per step A survivor; `continues` decides what goes into step C."""
    surv = A[A["survives"]].reset_index(drop=True)
    cells = [(r.signal, r.horizon) for r in surv.itertuples() if r.signal in X.PEER_SIGNALS]
    null = dict(zip(cells, random_peer_ics(P, cells, draws).T)) if cells else {}
    rows = []
    for r in surv.itertuples():
        c = (r.signal, r.horizon)
        row = {"signal": r.signal, "horizon": r.horizon, "ic": r.ic, "random_mean": np.nan, "random_p95": np.nan,
               "beats": np.nan, "continues": True}
        if c in null:
            p95 = float(np.percentile(null[c], X.RANDOM_PCT))
            row.update({"random_mean": float(null[c].mean()), "random_p95": p95, "beats": float((r.ic > null[c]).mean()),
                        "continues": bool(r.ic > p95)})
            if log:
                _log_ic(f"r11-B-{r.signal}-{r.horizon}", "discovery", r._asdict(),
                        f"R11 step B (units: Spearman IC): linked peers vs {draws} draws of random same-sector peers, "
                        f"random mean {row['random_mean']:+.4f}, 95th pct {p95:+.4f}, continues={row['continues']}")
        rows.append(row)
    return pd.DataFrame(rows, columns=["signal", "horizon", "ic", "random_mean", "random_p95", "beats", "continues"])


# ------------------------------------------------------------------------------------------------
# step C
# ------------------------------------------------------------------------------------------------
def composite(sigs: list[np.ndarray], member: np.ndarray) -> np.ndarray:
    """Mean of ranks (missing = 0, at least one finite), re-ranked within the day."""
    st = np.stack(sigs)
    fin = np.isfinite(st)
    return rank_cs(np.where(fin.any(0), np.where(fin, st, 0.0).mean(0), np.nan), member)


def step_c(P: dict, B: pd.DataFrame) -> dict[str, dict]:
    """horizon -> {"signals", "score"} for every horizon with a continuing cell."""
    out = {}
    for h in X.HORIZONS:
        names = B[(B["horizon"] == h) & B["continues"].astype(bool)]["signal"].tolist()
        if names:
            out[h] = {"signals": names, "score": composite([P["sigs"][s] for s in names], P["w"].member)}
    return out


# ------------------------------------------------------------------------------------------------
# step D and the two frozen looks
# ------------------------------------------------------------------------------------------------
def basket_score(P: dict, rank: np.ndarray) -> np.ndarray:
    """Residual of a same-day OLS of the composite rank on rank(beta_d)."""
    w = P["w"]
    return ols_residual(rank, rank_cs(ensure_beta(w), w.member), w.member)


def loss_columns(w: Wide) -> list[int]:
    return [w.syms.index(s) for s in X.TOTAL_LOSS if s in w.syms]


def run_basket(P: dict, rank: np.ndarray, period: str, k: int, band: float) -> pd.DataFrame:
    """Daily frame of one basket, hedged in SPY."""
    w = P["w"]
    first, last = book_span(w, period)
    score = basket_score(P, rank)
    book = Book(k=k, cap=round(X.SECTOR_CAP_SHARE * k), borrow_bps_year=X.BORROW_BPS_YEAR)
    raw = rolling_basket(score, w.member & np.isfinite(score), w.f["close"], slippage_matrix(w.f["atr_close"]), w.sector,
                         w.days, band, book, first=first, last=last, beta=w.f["beta"], ffill=True,
                         total_loss=loss_columns(w))
    return hedged(P, "d5", raw)  # "d5" only selects the close-to-close branch, at R10's 1 bp a side


def market_slope(w: Wide, df: pd.DataFrame) -> float:
    """OLS slope of the net daily returns on SPY's return over the same close-to-close day."""
    pos = {d: k for k, d in enumerate(w.days)}
    i = np.array([pos[d] for d in df["day"]])
    i, y = i[:-1], df["net"].to_numpy(float)[:-1]  # the last row is flat
    c = w.spy["close"]
    x = c[i + 1] / c[i] - 1
    ok = np.isfinite(x) & np.isfinite(y)
    return float(np.polyfit(x[ok], y[ok], 1)[0])


def _describe(P: dict, df: pd.DataFrame) -> dict:
    return {**describe(df), "slope": market_slope(P["w"], df)}


def _log_book(name: str, period: str, st: dict, desc: str, k: int) -> None:
    from .experiments import Experiment, log_result

    s = {"period": X.PERIODS[period], "setups": int(st["days"] * 2 * k), "trades_per_day": 2 * k * st["turnover"],
         "gross_r": st["gross_bps"], "cost_r": st["cost_bps"],
         "net": {"n": st["days"], "avg": st["net_bps"], "ci_lo": float("nan"), "ci_hi": float("nan")},
         "months_positive": st["months"]}
    d = (f"{desc} (units: bps of capital a day, not R); Sharpe {st['sharpe']:+.2f} "
         f"[{st['sharpe_lo']:+.2f}, {st['sharpe_hi']:+.2f}], 2x costs {st['net2x_bps']:+.2f} bps, "
         f"turnover {st['turnover']:.1%}, maxDD {st['max_dd_pct']:.1f}%, SPY slope {st['slope']:+.2f}")
    log_result(Experiment(name, d), s, include_holdout=False)


def step_d(P: dict, comps: dict[str, dict], log: bool = True) -> tuple[dict[str, dict], pd.DataFrame]:
    """(frozen config per horizon, all discovery configs)."""
    finals, rows = {}, []
    for h, c in comps.items():
        best = None
        for k in X.BASKET_K:
            for band in X.BASKET_BANDS:
                name = f"r11-D-{h}-k{k}-band{round(band * 100)}"
                st = _describe(P, run_basket(P, c["score"], "discovery", k, band))
                rows.append({"config": name, "horizon": h, "k": k, "band": band, **st})
                if log:
                    _log_book(name, "discovery", st, f"R11 step D basket, discovery; score = {'+'.join(c['signals'])}", k)
                if np.isfinite(st["sharpe"]) and (best is None or st["sharpe"] > best["discovery"]["sharpe"]):
                    best = {"name": name, "horizon": h, "k": k, "band": band, "score": c["score"],
                            "signals": c["signals"], "discovery": st}
        if best is not None:
            finals[h] = best
    return finals, pd.DataFrame(rows)


def run_check(P: dict, fin: dict, log: bool = True) -> dict:
    """The one look at 2022-23 for a frozen basket."""
    st = _describe(P, run_basket(P, fin["score"], "check", fin["k"], fin["band"]))
    if log:
        _log_book(fin["name"], "check", st, "R11 frozen basket, check", fin["k"])
    return st


def _require_check(name: str, check: dict | None) -> None:
    if not check or not check.get("net_bps", float("nan")) > 0:
        got = "missing" if not check else f"{check.get('net_bps', float('nan')):+.2f} bps"
        raise GateClosed(f"{name}: confirmation refused, check net must be > 0 (got {got})")


def run_confirm(P: dict, fin: dict, check: dict | None, log: bool = True) -> dict:
    """The one look at 2024-01..2026-09, only for a config whose check net is positive."""
    _require_check(fin["name"], check)
    st = _describe(P, run_basket(P, fin["score"], "confirm", fin["k"], fin["band"]))
    if log:
        _log_book(fin["name"], "confirm", st, "R11 frozen basket, confirmation", fin["k"])
    return st


# ------------------------------------------------------------------------------------------------
# pairs
# ------------------------------------------------------------------------------------------------
PAIRS_NAME = "r11-pairs"


def pairs_frame(P: dict, period: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    w = P["w"]
    first, last = book_span(w, period)
    return pairs_backtest(w, P["fm"], slippage_matrix(w.f["atr_close"]), first, last, loss_columns(w))


def run_pairs(P: dict, period: str, check: dict | None = None, log: bool = True) -> dict:
    """The pairs config in one period; `confirm` needs a positive `check`."""
    if period == "confirm":
        _require_check(PAIRS_NAME, check)
    df, trades = pairs_frame(P, period)
    st = {**_describe(P, df), "avg_open": float(df["n_open"].mean()), "trades": len(trades)}
    if log:
        _log_book(PAIRS_NAME, period, st, f"R11 pairs, {period}; {st['trades']} trades, {st['avg_open']:.1f} pairs open "
                  "on average", X.N_PAIRS)
    return st


# ------------------------------------------------------------------------------------------------
# verdict
# ------------------------------------------------------------------------------------------------
def verdict(check: dict, confirm: dict, disc_sr: Sequence[float]) -> dict:
    """The pass bar. `disc_sr` = daily discovery Sharpes of every basket config run plus the pairs config."""
    sr = np.asarray(disc_sr, float)
    fin = sr[np.isfinite(sr)]
    var = float(np.var(fin, ddof=1)) if len(fin) > 1 else 0.0
    dsr = deflated_sharpe(confirm["sr_daily"], confirm["days"], confirm["skew"], confirm["kurt"], var, len(sr))
    ok, why = X.passes(check, confirm, dsr, confirm["slope"])
    return {"pass": ok, "why": why, "dsr": dsr, "sr_var": var, "n_trials": len(sr)}


# ------------------------------------------------------------------------------------------------
# sanity checks on real data
# ------------------------------------------------------------------------------------------------
def shuffle_names(sig: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Permute each day's finite values among the names that have one."""
    out = sig.copy()
    for d in range(len(sig)):
        c = np.flatnonzero(np.isfinite(sig[d]))
        out[d, c] = sig[d, rng.permutation(c)]
    return out


def label_shuffle(P: dict, A: pd.DataFrame, n_draws: int = SHUFFLE_DRAWS) -> pd.DataFrame:
    """Every surviving cell with names permuted within the day. `ok` judges the mean of
    `n_draws` permutations (exp_r11 amendment 1); `se` is the sampling error of that mean."""
    rows = []
    for r in A[A["survives"]].itertuples():
        days = period_days(P["w"], "discovery", r.horizon)
        sig, fast = P["sigs"][r.signal][days], FastIC(P["ys"][r.horizon][days])
        rng = np.random.default_rng(SHUFFLE_SEED)
        ics = [fast.mean(shuffle_names(sig, rng)) for _ in range(n_draws)]
        rows.append({"signal": r.signal, "horizon": r.horizon, "ic_shuffled": float(np.mean(ics)),
                     "se": 1 / math.sqrt(max(r.names - 1, 1) * max(r.days, 1) * n_draws),
                     "ok": bool(abs(np.mean(ics)) < SHUFFLE_MAX)})
    return pd.DataFrame(rows, columns=["signal", "horizon", "ic_shuffled", "se", "ok"])


def r10_reproduction(P: dict | None = None, progress=print) -> dict:
    """rev5d at d5 without dividends against R10's discovery IC. Repeats a logged R10 cell: not logged."""
    P = prepare(dividends=False, names=("rev5d",), progress=progress) if P is None else P
    if P.get("dividends") is not False:
        raise ValueError("the R10 reproduction needs prepare(dividends=False)")
    ic = cell_stats(P, P["sigs"]["rev5d"], "d5")["ic"]
    return {"ic": ic, "expected": R10_REV5D_IC, "ok": bool(abs(ic - R10_REV5D_IC) <= R10_TOL)}


def validation_basket(P: dict, log: bool = True) -> dict:
    """For the independent implementation: peergap5's discovery IC, and the basket on beta-neutral
    peergap5 with k 50 and band 0.20. Not a candidate; it selects nothing."""
    df = run_basket(P, P["sigs"]["peergap5"], "discovery", 50, 0.20)
    st = _describe(P, df)
    if log:
        _log_book("r11-validation-peergap5-k50-band20", "discovery", st,
                  "R11 validation basket for the independent implementation, not a candidate", 50)
    return {"ic": {h: cell_stats(P, P["sigs"]["peergap5"], h)["ic"] for h in X.HORIZONS}, "stats": st, "frame": df}


# ------------------------------------------------------------------------------------------------
# stages and report
# ------------------------------------------------------------------------------------------------
STAGES = ("a", "b", "d", "check", "confirm", "pairs", "all")


def run_stages(P: dict, stage: str, log: bool = True, progress=print) -> dict:
    """Run one stage (or "all") on a prepared state. Earlier stages are recomputed without logging."""
    if stage not in STAGES:
        raise ValueError(f"unknown stage {stage!r}; one of {', '.join(STAGES)}")
    every = stage == "all"
    R: dict = {"stage": stage, "notes": []}

    def lg(s: str) -> bool:
        return log and (every or stage == s)

    want_pairs = every or stage in ("pairs", "confirm")
    if stage != "pairs":
        R["A"] = step_a(P, lg("a"))
        progress(f"step A: {int(R['A']['survives'].sum())} of {len(R['A'])} cells survive")
        if every or stage == "a":
            R["shuffle"] = label_shuffle(P, R["A"])
            if not R["shuffle"]["ok"].all():
                R["notes"].append("STOP: a label-shuffle check failed; explain it before going on.")
                if every:
                    return R
        if stage == "a":
            return R
        if R["A"]["survives"].any():
            R["B"] = step_b(P, R["A"], lg("b"))
            progress(f"step B: {int(R['B']['continues'].sum())} of {len(R['B'])} cells continue")
        else:
            R["notes"].append("Gate: no cell survived step A, so the basket track stops.")
        if stage == "b":
            return R
        comps = step_c(P, R["B"]) if "B" in R else {}
        if "B" in R and not comps:
            R["notes"].append("Gate: no cell continued after step B, so the basket track stops.")
        R["finals"], R["disc"] = step_d(P, comps, lg("d"))
        progress(f"step D: frozen {', '.join(f['name'] for f in R['finals'].values()) or 'nothing'}")
        if stage == "d":
            return R
        R["check"] = {h: run_check(P, f, lg("check")) for h, f in R["finals"].items()}
        progress("check done")
        if stage == "check":
            return R
    if want_pairs:
        R["pairs"] = {p: run_pairs(P, p, log=lg("pairs")) for p in ("discovery", "check")}
        progress("pairs discovery and check done")
        if stage == "pairs":
            return R

    # confirmation: only configs with a positive check
    R["confirm"], R["verdict"] = {}, {}
    disc_sr = [*(R["disc"]["sr_daily"] if len(R["disc"]) else []), R["pairs"]["discovery"]["sr_daily"]]
    todo = [(f["name"], R["check"][h], lambda c, f=f: run_confirm(P, f, c, lg("confirm"))) for h, f in R["finals"].items()]
    todo.append((PAIRS_NAME, R["pairs"]["check"], lambda c: run_pairs(P, "confirm", c, lg("confirm"))))
    for name, chk, run in todo:
        try:
            st = run(chk)
        except GateClosed as e:
            R["notes"].append(f"Gate: {e}")
            continue
        R["confirm"][name] = st
        R["verdict"][name] = verdict(chk, st, disc_sr)
    progress(f"confirmation run for {len(R['confirm'])} config(s)")
    return R


def _book_row(name: str, period: str, s: dict) -> str:
    yrs = ", ".join(f"{k}: {v:+.1f}" for k, v in s["by_year"].items())
    flag = " **CHECK FOR A BUG (Sharpe > 2)**" if s["sharpe"] > MAX_BELIEVABLE_SHARPE else ""
    return (f"| {name}{flag} | {period} | {s['days']} | {s['gross_bps']:+.2f} | {s['cost_bps']:.2f} | {s['net_bps']:+.2f} | "
            f"{s['net2x_bps']:+.2f} | {s['sharpe']:+.2f} [{s['sharpe_lo']:+.2f}, {s['sharpe_hi']:+.2f}] | "
            f"{s['max_dd_pct']:.1f} | {s['turnover']:.1%} | {s['months']} ({s['months_pos']:.0%}) | {s['slope']:+.2f} | {yrs} |")


BOOK_HEAD = ["| config | period | days | gross bps/day | cost | net | net at 2x costs | Sharpe [95% CI] | max DD % | "
             "turnover | months + | SPY slope | per year (net) |", "|" + "---|" * 13]


def report(P: dict, R: dict) -> str:
    L = [f"## R11 results (stage {R['stage']})", "",
         f"{P['w'].D} sessions x {P['w'].N} symbols; dividends {P.get('dividends')}; EDGAR {P.get('edgar')}; "
         f"breaks repaired {P.get('breaks')}", ""]
    if "r10" in R:
        r = R["r10"]
        L += [f"R10 reproduction (rev5d, d5, no dividends): IC {r['ic']:+.4f}, expected {r['expected']:+.4f}: "
              f"{'ok' if r['ok'] else '**FAILED**'}", ""]
    if "A" in R:
        L += [f"### Step A: discovery ICs ({len(R['A'])} cells, Holm)", "",
              "| signal | horizon | mean IC | NW t | Holm p | months IC > 0 | decile spread bps | names/day | days | survives |",
              "|" + "---|" * 10]
        for r in R["A"].itertuples():
            L.append(f"| {r.signal} | {r.horizon} | {r.ic:+.4f} | {r.t:+.2f} | {r.holm_p:.3g} | {r.months} | "
                     f"{r.spread_bps:+.2f} | {r.names:.0f} | {r.days} | {'**yes**' if r.survives else 'no'} |")
        L.append("")
    if len(R.get("shuffle", [])):
        L += ["### Sanity: names shuffled within the day", "", md_table(R["shuffle"], "+.4f"), "",
              f"`ok` = |mean IC over {SHUFFLE_DRAWS} permutations| < {SHUFFLE_MAX}; `se` is its sampling error.", ""]
    if "B" in R:
        L += [f"### Step B: linked peers against {X.RANDOM_DRAWS} draws of random same-sector peers", "",
              md_table(R["B"], "+.4f"), ""]
    if len(R.get("disc", [])):
        L += ["### Step D: discovery baskets (hedged in SPY)", "", *BOOK_HEAD]
        L += [_book_row(r["config"], "discovery", r) for r in R["disc"].to_dict("records")]
        L += ["", *(f"- Frozen for {h}: {f['name']} (score: {', '.join(f['signals'])})" for h, f in R["finals"].items()), ""]
    looks = [(f["name"], "check", R["check"][h]) for h, f in R.get("finals", {}).items() if h in R.get("check", {})]
    looks += [(PAIRS_NAME, p, s) for p, s in R.get("pairs", {}).items()]
    looks += [(n, "confirm", s) for n, s in R.get("confirm", {}).items()]
    if looks:
        L += ["### Frozen configs", "", *BOOK_HEAD, *(_book_row(*x) for x in looks), ""]
    for p, s in R.get("pairs", {}).items():
        L.append(f"- Pairs, {p}: {s['trades']} trades, {s['avg_open']:.1f} of {X.N_PAIRS} pairs open on average")
    for name, v in R.get("verdict", {}).items():
        L.append(f"- {name}: {'**PASS**' if v['pass'] else 'fail'} (deflated Sharpe {v['dsr']:.3f}, N = {v['n_trials']})"
                 + ("" if v["pass"] else f": {'; '.join(v['why'])}"))
    L += ["", *(f"- {n}" for n in R["notes"])]
    return "\n".join(L).rstrip() + "\n"


def run_stage(stage: str = "all", progress=print, log: bool = True) -> str:
    """Load the real data, run one stage, return the markdown report. Stages "a" and "all" start with
    the R10 reproduction and stop there if it fails."""
    if stage not in STAGES:
        raise ValueError(f"unknown stage {stage!r}; one of {', '.join(STAGES)}")
    rep = None
    if stage in ("a", "all"):
        P0 = prepare(dividends=False, names=("rev5d",), progress=progress)
        rep = r10_reproduction(P0)
        if not rep["ok"]:
            return report(P0, {"stage": stage, "r10": rep, "notes": ["STOP: R10 was not reproduced; explain it first."]})
        del P0
    P = prepare(progress=progress)
    R = run_stages(P, stage, log, progress)
    if rep:
        R["r10"] = rep
    return report(P, R)
