"""R10 (issue #75): dollar-neutral daily basket backtests and their statistics.

Book: $1 long + $1 short per $1 of capital; each of the k names on a side gets 1/k. A day's return
is mean(long leg returns) - mean(short leg returns), in bps of capital.

- intraday_basket: every day, long the top k / short the bottom k (<= `cap` names per sector per
  side) at the entry price, flat at the exit price. Every leg pays slippage on entry and exit.
- rolling_basket: decided at the close of day d, held to the close of d+1, re-decided daily. With
  a hold band, a held long stays while its rank is in the top `band` of the day (short: bottom
  `band`); free slots are filled best-first. Costs are paid only on entries and exits.
- Short borrow: `borrow_bps_year` / 252 per session on the short notional held.
A leg whose exit price is missing (halt, delisting) earns 0 and pays the exit cost. rolling_basket
can instead mark positions at the last traded price and write named columns down to 0 on the first
session after their last bar (`ffill`, `total_loss`: R11's missing-close rule, off by default).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..costs import DEFAULT_COST, CostModel


def slippage_matrix(atr: np.ndarray, cost: CostModel = DEFAULT_COST) -> np.ndarray:
    """Per-side slippage in bps for every cell of a 1-min ATR% matrix (NaN ATR -> the floor)."""
    a = np.where(np.isfinite(atr), atr, 0.0)
    return np.maximum(cost.min_bps, cost.atr_frac * a * 100)


def _pct_rank(score: np.ndarray, valid: np.ndarray) -> np.ndarray:
    s = pd.Series(np.where(valid, score, np.nan))
    n = valid.sum()
    return (s.rank(method="average") / max(n, 1)).to_numpy()


def pick(score: np.ndarray, valid: np.ndarray, sector: np.ndarray, k: int, cap: int, side: str,
         keep: list[int] | None = None, exclude: set[int] | None = None) -> list[int]:
    """Indices of the side's names: `keep` first, then best-first by score (desc for long, asc for
    short) until k names, at most `cap` per sector (kept names count toward the cap)."""
    chosen = list(keep or [])
    per_sec: dict[int, int] = {}
    for j in chosen:
        per_sec[sector[j]] = per_sec.get(sector[j], 0) + 1
    ex = set(chosen) | (exclude or set())
    cand = np.flatnonzero(valid & np.isfinite(score))
    order = cand[np.argsort(-score[cand] if side == "long" else score[cand], kind="stable")]
    for j in order:
        if len(chosen) >= k:
            break
        if j in ex or per_sec.get(sector[j], 0) >= cap:
            continue
        chosen.append(int(j))
        per_sec[sector[j]] = per_sec.get(sector[j], 0) + 1
    return chosen


@dataclass
class Book:
    k: int = 10
    cap: int = 3
    borrow_bps_year: float = 50.0

    @property
    def borrow_bps_day(self) -> float:
        return self.borrow_bps_year / 252.0


def intraday_basket(score: np.ndarray, valid: np.ndarray, entry: np.ndarray, exit_: np.ndarray,
                    slip_in: np.ndarray, slip_out: np.ndarray, sector: np.ndarray, days: np.ndarray,
                    book: Book = Book(), beta: np.ndarray | None = None) -> pd.DataFrame:
    """`beta` (optional, causal betas) adds the book's net beta `bb` = mean long beta - mean short
    beta, for the beta-hedged diagnostic."""
    rows = []
    for d in range(len(days)):
        ok = valid[d] & np.isfinite(score[d]) & np.isfinite(entry[d])
        if ok.sum() < 2 * book.k:
            continue
        L = pick(score[d], ok, sector, book.k, book.cap, "long")
        S = pick(score[d], ok, sector, book.k, book.cap, "short", exclude=set(L))
        if len(L) < book.k or len(S) < book.k:
            continue
        r = exit_[d] / entry[d] - 1
        r = np.where(np.isfinite(r), r, 0.0)
        gross = r[L].mean() - r[S].mean()
        legs = L + S
        cost = (slip_in[d, legs] + slip_out[d, legs]).sum() / book.k / 1e4  # each leg 1/k of $1
        borrow = book.borrow_bps_day / 1e4
        rows.append({"day": days[d], "gross": gross, "cost": cost, "borrow": borrow,
                     "entries": 2 * book.k, "exits": 2 * book.k, "n_long": len(L), "n_short": len(S),
                     "bb": _book_beta(beta, d, L, S, book.k)})
    return _finish(pd.DataFrame(rows), book)


def forward_returns(close: np.ndarray, total_loss: Sequence[int] = ()) -> np.ndarray:
    """(D, N) return from the mark of session d to the mark of session d+1; the last row is 0.
    Mark = last traded close (forward fill), so a missing close earns 0 and the whole move is booked
    when the name trades again. Columns in `total_loss` return -100% on the first session after their
    last finite close, and 0 afterwards. A name that has not traded yet earns 0."""
    mark = pd.DataFrame(close).ffill().to_numpy(dtype=float)
    out = np.zeros(close.shape)
    with np.errstate(invalid="ignore", divide="ignore"):
        out[:-1] = mark[1:] / mark[:-1] - 1
    out[~np.isfinite(out)] = 0.0
    for j in total_loss:
        bars = np.flatnonzero(np.isfinite(close[:, j]))
        if len(bars) and bars[-1] < len(close) - 1:
            out[bars[-1], j] = -1.0
    return out


def rolling_basket(score: np.ndarray, valid: np.ndarray, close: np.ndarray, slip: np.ndarray,
                   sector: np.ndarray, days: np.ndarray, band: float | None, book: Book = Book(),
                   first: int = 0, last: int | None = None, beta: np.ndarray | None = None,
                   ffill: bool = False, total_loss: Sequence[int] = ()) -> pd.DataFrame:
    """Decide at the close of days first..last-1 and earn close d -> close d+1. At `last` the book
    is closed (exit costs paid). `band` None = re-pick the top/bottom k every day.
    `ffill` marks positions with forward_returns; `total_loss` (columns, needs ffill) lose 100%."""
    if len(total_loss) and not ffill:
        raise ValueError("total_loss needs ffill=True")
    fwd = forward_returns(close, total_loss) if ffill else None
    last = len(days) - 1 if last is None else last
    longs: list[int] = []
    shorts: list[int] = []
    rows = []
    for d in range(first, last + 1):
        final = d == last
        ok = valid[d] & np.isfinite(score[d]) & np.isfinite(close[d])
        if final or ok.sum() < 2 * book.k:
            newL, newS = ([], []) if final else (longs, shorts)
        else:
            if band is None:
                keepL, keepS = [], []
            else:
                pr = _pct_rank(score[d], ok)
                keepL = [j for j in longs if ok[j] and pr[j] >= 1 - band]
                keepS = [j for j in shorts if ok[j] and pr[j] <= band]
            newL = pick(score[d], ok, sector, book.k, book.cap, "long", keep=keepL, exclude=set(keepS))
            newS = pick(score[d], ok, sector, book.k, book.cap, "short", keep=keepS, exclude=set(newL))
        entries = len(set(newL) - set(longs)) + len(set(newS) - set(shorts))
        exits = len(set(longs) - set(newL)) + len(set(shorts) - set(newS))
        # a name that flips from long to short trades twice (both legs pay)
        traded = list(set(newL) ^ set(longs)) + list(set(newS) ^ set(shorts))
        cost = slip[d, traded].sum() / book.k / 1e4 if traded else 0.0
        longs, shorts = newL, newS
        gross = 0.0
        if not final and (longs or shorts):
            if fwd is not None:
                r = fwd[d]
            else:
                r = close[d + 1] / close[d] - 1
                r = np.where(np.isfinite(r), r, 0.0)
            gross = (r[longs].sum() - r[shorts].sum()) / book.k
        borrow = book.borrow_bps_day / 1e4 * len(shorts) / book.k
        rows.append({"day": days[d], "gross": gross, "cost": cost, "borrow": borrow, "entries": entries,
                     "exits": exits, "n_long": len(longs), "n_short": len(shorts),
                     "bb": _book_beta(beta, d, longs, shorts, book.k)})
    return _finish(pd.DataFrame(rows), book)


def _book_beta(beta: np.ndarray | None, d: int, L: list[int], S: list[int], k: int) -> float:
    if beta is None or not (L or S):
        return float("nan")
    b = np.where(np.isfinite(beta[d]), beta[d], 1.0)
    return float((b[L].sum() - b[S].sum()) / k)


def _finish(df: pd.DataFrame, book: Book) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["day", "gross", "cost", "borrow", "net", "net2x", "turnover"])
    df["net"] = df["gross"] - df["cost"] - df["borrow"]
    df["net2x"] = df["gross"] - 2 * (df["cost"] + df["borrow"])
    df["turnover"] = df["entries"] / (2 * book.k)  # one-way: share of the 2k positions opened that day
    return df


# ------------------------------------------------------------------------------------------------
# statistics
# ------------------------------------------------------------------------------------------------
def sharpe(x: np.ndarray) -> float:
    x = np.asarray(x, float)
    if len(x) < 2 or np.std(x, ddof=1) == 0:
        return float("nan")
    return float(np.mean(x) / np.std(x, ddof=1) * math.sqrt(252))


def block_bootstrap_sharpe(x: np.ndarray, months: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% CI of the annualised Sharpe, resampling whole calendar months with replacement."""
    x = np.asarray(x, float)
    uniq, inv = np.unique(months, return_inverse=True)
    if len(uniq) < 3:
        return (float("nan"), float("nan"))
    s1 = np.bincount(inv, weights=x)
    s2 = np.bincount(inv, weights=x * x)
    n = np.bincount(inv).astype(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    S1, S2, N = s1[idx].sum(1), s2[idx].sum(1), n[idx].sum(1)
    mean = S1 / N
    var = (S2 - N * mean ** 2) / (N - 1)
    sr = mean / np.sqrt(var) * math.sqrt(252)
    lo, hi = np.nanpercentile(sr, [2.5, 97.5])
    return float(lo), float(hi)


def max_drawdown(x: np.ndarray) -> float:
    eq = np.cumsum(np.asarray(x, float))
    peak = np.maximum.accumulate(np.r_[0.0, eq])[1:]
    return float((eq - peak).min()) if len(eq) else float("nan")


def _norm_ppf(p: float) -> float:
    from scipy.stats import norm

    return float(norm.ppf(p))


def deflated_sharpe(sr: float, T: int, skew: float, kurt: float, sr_var: float, n_trials: int) -> float:
    """Bailey & Lopez de Prado (2014) deflated Sharpe probability. `sr` and `sr_var` are per-period
    (daily, not annualised); `kurt` is the plain (not excess) kurtosis."""
    from scipy.stats import norm

    if not (np.isfinite(sr) and T > 2):
        return float("nan")
    g = 0.5772156649015329
    if n_trials > 1 and sr_var > 0:
        sr0 = math.sqrt(sr_var) * ((1 - g) * _norm_ppf(1 - 1 / n_trials) + g * _norm_ppf(1 - 1 / (n_trials * math.e)))
    else:
        sr0 = 0.0
    den = 1 - skew * sr + (kurt - 1) / 4 * sr * sr
    if den <= 0:
        return float("nan")
    return float(norm.cdf((sr - sr0) * math.sqrt(T - 1) / math.sqrt(den)))


def describe(df: pd.DataFrame, n_boot: int = 2000) -> dict:
    """Gross / cost / net bps a day, Sharpe [monthly block CI], drawdown, turnover, months, years."""
    from scipy.stats import kurtosis, skew

    if df.empty:
        return {"days": 0}
    x = df["net"].to_numpy(float)
    day = pd.to_datetime(df["day"])
    month = day.dt.strftime("%Y-%m").to_numpy()
    lo, hi = block_bootstrap_sharpe(x, month, n_boot=n_boot)
    bym = pd.Series(x).groupby(month).sum()
    byy = pd.Series(x).groupby(day.dt.year.to_numpy()).mean() * 1e4
    return {
        "days": int(len(df)),
        "gross_bps": float(df["gross"].mean() * 1e4),
        "cost_bps": float((df["cost"] + df["borrow"]).mean() * 1e4),
        "net_bps": float(x.mean() * 1e4),
        "net2x_bps": float(df["net2x"].mean() * 1e4),
        "sharpe": sharpe(x),
        "sharpe_lo": lo,
        "sharpe_hi": hi,
        "sharpe2x": sharpe(df["net2x"].to_numpy(float)),
        "sr_daily": float(x.mean() / x.std(ddof=1)) if x.std(ddof=1) > 0 else float("nan"),
        "skew": float(skew(x)),
        "kurt": float(kurtosis(x, fisher=False)),
        "max_dd_pct": max_drawdown(x) * 100,
        "turnover": float(df["turnover"].mean()),
        "months_pos": float((bym > 0).mean()),
        "months": f"{int((bym > 0).sum())}/{len(bym)}",
        "by_year": {int(k): round(float(v), 2) for k, v in byy.items()},
    }
