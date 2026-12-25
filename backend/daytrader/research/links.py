"""R11: linked stocks. Peer tables, the peer and PCA signals, and the classic pairs test.

The rules are pre-registered in research/exp_r11.py; this file only computes them. Everything that
is decided on day d uses closes up to d-1 and the 15:55 price of day d (`p1555`); links are formed on
the first session F of a month from sessions F-252 .. F-1 and used until the next formation.

- build_formations: peers and top pairs at every formation (one correlation matrix each).
- PeerData + peer_signals: signals 1-6 for ANY peer table, so step B's random peers go through
  exactly the same code as the linked peers.
- pca_gap: signal 7. rev5d (signal 8) comes from signals.py.
- pairs_backtest: the pairs config, in the frame portfolio.describe expects, plus `n_open`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from . import exp_r11 as X
from .panel import Wide, daily_returns, ensure_beta, rank_cs
from .portfolio import Book, _finish, forward_returns

PEER_LAGS = (1, 5, 21)
DECISION_MINUTE = 15 * 60 + 55


# ------------------------------------------------------------------------------------------------
# formation days
# ------------------------------------------------------------------------------------------------
def formation_days(days: np.ndarray, window: int = X.FORM_WINDOW) -> np.ndarray:
    """Indices of the first session of every calendar month with at least `window` earlier sessions."""
    ym = np.array([d.year * 12 + d.month for d in days])
    first = np.flatnonzero(np.r_[True, ym[1:] != ym[:-1]])
    return first[first >= window]


def formation_index(D: int, forms: np.ndarray) -> np.ndarray:
    """For every session, the position in `forms` of the formation in force (-1 = none yet)."""
    return np.searchsorted(forms, np.arange(D), side="right") - 1


def residual_returns(w: Wide) -> np.ndarray:
    """u: daily close-to-close return minus beta_d x SPY's."""
    r, rm = daily_returns(w)
    return r - ensure_beta(w) * rm[:, None]


# ------------------------------------------------------------------------------------------------
# peers and pairs at each formation
# ------------------------------------------------------------------------------------------------
@dataclass
class Formations:
    days: np.ndarray  # (nF,) session index of each formation
    fidx: np.ndarray  # (D,) formation in force on each session, -1 before the first
    cand: np.ndarray  # (nF, N) bool
    peers: np.ndarray  # (nF, N, 10) column of each peer, -1 = no peer in that slot
    pairs: list[np.ndarray]  # per formation (<=100, 2) columns a < b, highest correlation first


def pairwise_corr(u: np.ndarray, min_obs: int = X.FORM_MIN_OBS) -> np.ndarray:
    """Pearson correlation of every pair of columns over their common finite rows (NaN if fewer than
    `min_obs`)."""
    m = np.isfinite(u)
    n1 = np.maximum(m.sum(0), 1)
    v = np.where(m, u, 0.0)
    v = np.where(m, v - v.sum(0) / n1, 0.0)  # centring only improves the arithmetic
    M = m.astype(float)
    n = M.T @ M
    sx = v.T @ M  # sum of x_i over the rows common to i and j
    sxx = (v * v).T @ M
    with np.errstate(invalid="ignore", divide="ignore"):
        cov = v.T @ v - sx * sx.T / n
        var = sxx - sx * sx / n
        c = cov / np.sqrt(var * var.T)
    c[(n < min_obs) | ~np.isfinite(c)] = np.nan
    return c


def top_peers(corr: np.ndarray, n_peers: int = X.N_PEERS, dup: float = X.DUPLICATE_CORR) -> np.ndarray:
    """(n, n_peers) row-wise highest correlations below `dup`, never self; -1 where there is none."""
    c = np.where(np.isfinite(corr) & (corr < dup), corr, -np.inf)
    np.fill_diagonal(c, -np.inf)
    order = np.argsort(-c, axis=1, kind="stable")[:, :n_peers]
    out = np.where(np.isfinite(np.take_along_axis(c, order, 1)), order, -1)
    if out.shape[1] < n_peers:
        out = np.hstack([out, np.full((len(out), n_peers - out.shape[1]), -1)])
    return out


def top_pairs(corr: np.ndarray, sector: np.ndarray, n_pairs: int = X.N_PAIRS, dup: float = X.DUPLICATE_CORR) -> np.ndarray:
    a, b = np.triu_indices(len(corr), 1)
    c = corr[a, b]
    ok = np.isfinite(c) & (c < dup) & (sector[a] == sector[b]) & (sector[a] >= 0)
    a, b, c = a[ok], b[ok], c[ok]
    o = np.argsort(-c, kind="stable")[:n_pairs]
    return np.column_stack([a[o], b[o]])


def build_formations(w: Wide) -> Formations:
    u = residual_returns(w)
    forms = formation_days(w.days)
    cand = np.zeros((len(forms), w.N), bool)
    peers = np.full((len(forms), w.N, X.N_PEERS), -1)
    pairs = []
    for k, F in enumerate(forms):
        win = u[F - X.FORM_WINDOW:F]
        cand[k] = w.member[F] & (np.isfinite(win).sum(0) >= X.FORM_MIN_OBS)
        cols = np.flatnonzero(cand[k])
        if len(cols) < 2:
            pairs.append(np.zeros((0, 2), int))
            continue
        corr = pairwise_corr(win[:, cols])
        t = top_peers(corr)
        peers[k, cols] = np.where(t >= 0, cols[t], -1)
        pairs.append(cols[top_pairs(corr, w.sector[cols])])
    return Formations(forms, formation_index(w.D, forms), cand, peers, pairs)


def random_peers(w: Wide, fm: Formations, rng: np.random.Generator, n_forms: int | None = None) -> np.ndarray:
    """Step B's null: every candidate gets N_PEERS random OTHER members (on F) of its own sector, drawn
    without replacement (all of them if there are fewer). Only the first `n_forms` formations."""
    n_forms = len(fm.days) if n_forms is None else n_forms
    out = np.full(fm.peers.shape, -1)
    for k in range(n_forms):
        mem = w.member[fm.days[k]]
        for s in np.unique(w.sector):
            if s < 0:
                continue
            pool = np.flatnonzero(mem & (w.sector == s))
            if len(pool) < 2:
                continue
            key = rng.random((len(pool), len(pool)))
            np.fill_diagonal(key, np.inf)  # self sorts last
            m = min(X.N_PEERS, len(pool) - 1)
            pickd = pool[np.argpartition(key, m - 1, axis=1)[:, :m]]
            has = fm.cand[k, pool]
            out[k, pool[has], :m] = pickd[has]
    return out


# ------------------------------------------------------------------------------------------------
# signals 1-6
# ------------------------------------------------------------------------------------------------
@dataclass
class PeerData:
    """What signals 1-6 need besides the peer table. Rows are sessions (or a subset, see `rows`)."""

    x: dict[int, np.ndarray]  # n -> beta-adjusted return close_{d-n} -> p1555_d
    fidx: np.ndarray
    member: np.ndarray
    news: np.ndarray  # True = fresh earnings, peergap5_nonews is neutral

    def rows(self, idx: np.ndarray) -> PeerData:
        return replace(self, x={k: v[idx] for k, v in self.x.items()}, fidx=self.fidx[idx],
                       member=self.member[idx], news=self.news[idx])


def x_return(w: Wide, n: int) -> np.ndarray:
    p, c = w.f["p1555"], w.f["close"]
    sc = w.spy["close"]
    with np.errstate(invalid="ignore", divide="ignore"):
        rm = w.spy["p1555"] / np.r_[np.full(n, np.nan), sc[:-n]] - 1
        return p / w.shift(c, n) - 1 - ensure_beta(w) * rm[:, None]


def news_mask(w: Wide, ev: pd.DataFrame | None, sessions: int = X.NEWS_SESSIONS) -> np.ndarray:
    """True on day d if a filing accepted before 15:55 on d has its first post-filing close on one of
    sessions d-4 .. d. `ev` comes from signals.earnings_events."""
    out = np.zeros((w.D, w.N), bool)
    if ev is None or ev.empty:
        return out
    days = pd.DatetimeIndex(pd.to_datetime(w.days)).tz_localize("America/New_York")
    dec = days + pd.Timedelta(minutes=DECISION_MINUTE)
    for r in ev.itertuples(index=False):
        first = r.post if r.t < dec[r.post] else r.post + 1
        out[first:r.post + sessions, r.col] = True
    return out


def peer_data(w: Wide, fm: Formations, ev: pd.DataFrame | None) -> PeerData:
    return PeerData({n: x_return(w, n) for n in PEER_LAGS}, fm.fidx, w.member, news_mask(w, ev))


def peer_mean(x: np.ndarray, fidx: np.ndarray, peers: np.ndarray, min_peers: int = X.MIN_PEERS) -> np.ndarray:
    """Plain mean of x over each name's peers with finite x; NaN with fewer than `min_peers`."""
    ok = np.isfinite(x)
    pad = np.zeros((len(x), 1))
    v = np.hstack([np.where(ok, x, 0.0), pad])  # the extra last column is what peer -1 points at
    m = np.hstack([ok.astype(float), pad])
    out = np.full(x.shape, np.nan)
    for k in np.unique(fidx[fidx >= 0]):
        rows = np.flatnonzero(fidx == k)
        cols = np.flatnonzero((peers[k] >= 0).sum(1) >= min_peers)
        if not len(cols):
            continue
        t = peers[k, cols]
        s = v[rows][:, t].sum(2)
        n = m[rows][:, t].sum(2)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[np.ix_(rows, cols)] = np.where(n >= min_peers, s / n, np.nan)
    return out


def ols_residual(y: np.ndarray, x: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Per row: residual of an OLS of y on an intercept and x over the valid names."""
    ok = valid & np.isfinite(y) & np.isfinite(x)
    n = ok.sum(1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        yc = np.where(ok, y - np.where(ok, y, 0.0).sum(1, keepdims=True) / n, 0.0)
        xc = np.where(ok, x - np.where(ok, x, 0.0).sum(1, keepdims=True) / n, 0.0)
        sxx = (xc * xc).sum(1, keepdims=True)
        b = np.where(sxx > 0, (xc * yc).sum(1, keepdims=True) / sxx, 0.0)
    return np.where(ok, yc - b * xc, np.nan)


def peer_signals(pd_: PeerData, peers: np.ndarray, names: Sequence[str] = X.PEER_SIGNALS) -> dict[str, np.ndarray]:
    """Ranked signals 1-6 for one peer table."""
    means: dict[int, np.ndarray] = {}

    def pm(n: int) -> np.ndarray:
        if n not in means:
            means[n] = peer_mean(pd_.x[n], pd_.fidx, peers)
        return means[n]

    out = {}
    for name in names:
        if name in ("peergap5", "peergap5_nonews"):
            if "peergap5" in out:
                rk = out["peergap5"]
            else:
                rk = rank_cs(-(pd_.x[5] - pm(5)), pd_.member)
            if name == "peergap5_nonews":
                rk = np.where(pd_.news & np.isfinite(rk), 0.0, rk)
        elif name == "peergap21":
            rk = rank_cs(-(pd_.x[21] - pm(21)), pd_.member)
        elif name in ("peerlead1", "peerlead5"):
            n = int(name.removeprefix("peerlead"))
            rk = rank_cs(ols_residual(pm(n), pd_.x[n], pd_.member), pd_.member)
        elif name == "peermom21":
            rk = rank_cs(pm(21), pd_.member)
        else:
            raise KeyError(name)
        out[name] = rk
    return out


# ------------------------------------------------------------------------------------------------
# signal 7: PCA s-score
# ------------------------------------------------------------------------------------------------
def s_scores(Y: np.ndarray, fac: np.ndarray) -> np.ndarray:
    """Raw signal (-s, or 0 if mean reversion is not fast enough) for the columns of Y (T returns) on
    the T factor returns `fac`."""
    A = np.column_stack([np.ones(len(fac)), fac])
    U, sv, _ = np.linalg.svd(A, full_matrices=False)
    U = U[:, sv > sv[0] * 1e-10]
    E = Y - U @ (U.T @ Y)
    C = np.cumsum(E, 0)
    x0, x1 = C[:-1], C[1:]
    d0, d1 = x0 - x0.mean(0), x1 - x1.mean(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        b = (d0 * d1).sum(0) / (d0 * d0).sum(0)
        a = x1.mean(0) - b * x0.mean(0)
        z = x1 - a - b * x0
        s_eq = z.std(0, ddof=1) / np.sqrt(1 - b * b)
        s = (C[-1] - a / (1 - b)) / s_eq
    fast = (b > 0) & (b < np.exp(-1 / X.PCA_MAX_DAYS))
    return np.where(fast, -s, 0.0)


def pca_gap(w: Wide, forms: np.ndarray) -> np.ndarray:
    """Unranked signal 7."""
    r, _ = daily_returns(w)
    with np.errstate(invalid="ignore", divide="ignore"):
        today = w.f["p1555"] / w.shift(w.f["close"], 1) - 1  # day d: prior close to 15:55
    out = np.full((w.D, w.N), np.nan)
    T = X.PCA_WINDOW
    for k, F in enumerate(forms):
        win = r[F - X.FORM_WINDOW:F]
        ok = np.isfinite(win)
        with np.errstate(invalid="ignore", divide="ignore"):
            cols = np.flatnonzero(w.member[F] & (ok.sum(0) >= X.PCA_MIN_OBS))
            if len(cols) < 2:
                continue
            sub = win[:, cols]
            mu, sd = np.nanmean(sub, 0), np.nanstd(sub, 0, ddof=1)
        good = sd > 0
        cols, sub, mu, sd = cols[good], sub[:, good], mu[good], sd[good]
        Z = np.where(np.isfinite(sub), (sub - mu) / sd, 0.0)
        V = np.linalg.svd(Z, full_matrices=False)[2][:X.PCA_FACTORS].T  # eigenvectors of Z'Z
        load = V / sd[:, None]
        end = forms[k + 1] if k + 1 < len(forms) else w.D
        lo = F - T + 1
        R = r[lo:end][:, cols]
        fr = np.nan_to_num(R) @ load
        ft = np.nan_to_num(today[F:end][:, cols]) @ load
        for d in range(F, end):
            Y = np.vstack([R[d - T + 1 - lo:d - lo], today[d, cols]])
            fin = np.isfinite(Y).all(0)
            if not fin.any():
                continue
            fac = np.vstack([fr[d - T + 1 - lo:d - lo], ft[d - F]])
            out[d, cols[fin]] = s_scores(Y[:, fin], fac)
    return out


# ------------------------------------------------------------------------------------------------
# pairs
# ------------------------------------------------------------------------------------------------
def pair_trades(z: np.ndarray, can_open: np.ndarray, open_z: float = X.PAIR_OPEN_Z,
                max_days: int = X.PAIR_MAX_DAYS) -> list[tuple[int, int, int, str]]:
    """Trades of one pair in one formation period: (entry row, exit row, side, reason). side = +1 long
    a / short b (z was negative: a is cheap). The last row is the forced exit, so nothing opens on it;
    after an exit the earliest new entry is the next row; NaN z = no decision (timed exits still run)."""
    out = []
    end = len(z) - 1
    entry, side, blocked = -1, 0, False
    for t in range(end + 1):
        if entry >= 0:
            crossed = np.isfinite(z[t]) and z[t] * side >= 0  # opened with z * side < 0
            why = "zero" if crossed else "days" if t - entry >= max_days else "month" if t == end else ""
            if why:
                out.append((entry, t, side, why))
                entry = -1
                blocked = why == "days" and not abs(z[t]) < open_z
            continue
        if blocked and abs(z[t]) < open_z:
            blocked = False
        if t < end and not blocked and can_open[t] and abs(z[t]) >= open_z:
            entry, side = t, (-1 if z[t] > 0 else 1)
    return out


def pairs_backtest(w: Wide, fm: Formations, slip: np.ndarray, first: int, last: int,
                   total_loss: Sequence[int] = (), n_pairs: int = X.N_PAIRS,
                   borrow_bps_year: float = X.BORROW_BPS_YEAR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(daily frame, trades) for sessions first..last. Row d earns close d -> close d+1 of the pairs
    held after the close of d and pays the costs of the trades at the close of d; the book is flat at
    `last`. Each leg is a constant 1/n_pairs of capital, as in rolling_basket."""
    p, c = w.f["p1555"], w.f["close"]
    fwd = forward_returns(c, total_loss)
    n = last - first + 1
    gross, cost, n_open, entries, exits = (np.zeros(n) for _ in range(5))
    trades = []
    for k, F in enumerate(fm.days):
        nxt = fm.days[k + 1] if k + 1 < len(fm.days) else w.D
        lo, hi = max(F, first), min(nxt - 1, last)
        if lo > hi or not len(fm.pairs[k]):
            continue
        a, b = fm.pairs[k].T
        with np.errstate(invalid="ignore", divide="ignore"):
            hist = np.log(c[F - X.FORM_WINDOW:F, a] / c[F - X.FORM_WINDOW:F, b])
            z = (np.log(p[lo:hi + 1, a] / p[lo:hi + 1, b]) - np.nanmean(hist, 0)) / np.nanstd(hist, 0, ddof=1)
        z[~np.isfinite(z)] = np.nan
        tradable = np.isfinite(c[lo:hi + 1, a]) & np.isfinite(c[lo:hi + 1, b])
        for i in range(len(a)):
            for e, x, side, why in pair_trades(z[:, i], tradable[:, i]):
                e, x = e + lo, x + lo
                held = slice(e - first, x - first)
                pnl = side * (fwd[e:x, a[i]] - fwd[e:x, b[i]]) / n_pairs
                gross[held] += pnl
                n_open[held] += 1
                legs = [a[i], b[i]]
                cost[e - first] += slip[e, legs].sum() / n_pairs / 1e4
                cost[x - first] += slip[x, legs].sum() / n_pairs / 1e4
                entries[e - first] += 2
                exits[x - first] += 2
                trades.append({"a": a[i], "b": b[i], "entry": e, "exit": x, "side": side, "why": why,
                               "z": z[e - lo, i], "gross": pnl.sum() * n_pairs})
    book = Book(k=n_pairs, borrow_bps_year=borrow_bps_year)
    df = pd.DataFrame({"day": w.days[first:last + 1], "gross": gross, "cost": cost,
                       "borrow": book.borrow_bps_day / 1e4 * n_open / n_pairs, "entries": entries, "exits": exits,
                       "n_open": n_open.astype(int)})
    return _finish(df, book), pd.DataFrame(trades, columns=["a", "b", "entry", "exit", "side", "why", "z", "gross"])
