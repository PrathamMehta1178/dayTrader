"""R10 (issue #75): the pre-registered cross-sectional signals.

Every signal is a (session x symbol) matrix computed AT a decision time from data stamped before
it, then ranked within the day into [-0.5, 0.5] among that day's members. Each is signed so that
a HIGHER value predicts a HIGHER forward residual return (the pre-registered direction; see
exp_r10.SIGNALS for the sign, the source and the cells each signal is tested in).

Decision times and the price each one sees ("P_dec"):
- "0945":  p0945 (close of the 09:44 bar); trades enter at p0946.
- "1530":  p1530 (close of the 15:29 bar); trades enter at p1531.
- "close": p1555 (close of the 15:54 bar, i.e. before the 15:50/15:55 market-on-close cut-offs);
           trades enter at the official close. Using 15:55 prices for the signal keeps the entry
           price out of the signal (no bid-ask bounce in the reversal signals).
Completed-session quantities (closes, volumes, intraday/overnight returns) use sessions d-1 and
earlier unless stated.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .panel import Wide, ensure_beta, rank_cs, resid_interval, residual

DECISIONS = ("0945", "1530", "close")
P_DEC = {"0945": "p0945", "1530": "p1530", "close": "p1555"}
V_DEC = {"0945": "vol_0945", "1530": "vol_1530", "close": "vol_1555"}
# the intraday window each intraday decision's target covers (for same-window seasonality)
WINDOW = {"0945": ("p0946", "p1555"), "1530": ("p1531", "p1555")}
PEAD_DAYS = 20  # an earnings reaction stays "live" for this many sessions after its first close
LOOKBACK = 20


def _prev(w: Wide, a: np.ndarray, k: int = 1) -> np.ndarray:
    return w.shift(a, k)


def _spy_prev(w: Wide, v: np.ndarray, k: int = 1) -> np.ndarray:
    out = np.full_like(v, np.nan, dtype=float)
    out[k:] = v[:-k]
    return out


def rolling_mean_prior(a: np.ndarray, n: int, min_obs: int) -> np.ndarray:
    """Mean of rows d-n .. d-1 (strictly before d), ignoring NaN; NaN if fewer than min_obs."""
    ok = np.isfinite(a)
    v = np.where(ok, a, 0.0)
    cs = np.vstack([np.zeros((1, a.shape[1])), np.cumsum(v, 0)])
    cn = np.vstack([np.zeros((1, a.shape[1])), np.cumsum(ok, 0)])
    d = np.arange(a.shape[0])
    lo = np.maximum(0, d - n)
    s, c = cs[d] - cs[lo], cn[d] - cn[lo]
    with np.errstate(invalid="ignore", divide="ignore"):
        out = s / c
    out[c < min_obs] = np.nan
    return out


def rolling_std_prior(a: np.ndarray, n: int, min_obs: int) -> np.ndarray:
    m = rolling_mean_prior(a, n, min_obs)
    m2 = rolling_mean_prior(a * a, n, min_obs)
    with np.errstate(invalid="ignore"):
        return np.sqrt(np.maximum(m2 - m * m, 0.0))


# ------------------------------------------------------------------------------------------------
# raw (unranked) signals; each returns a (D, N) matrix or None if not defined at that decision
# ------------------------------------------------------------------------------------------------
def rev1d(w: Wide, dec: str) -> np.ndarray:
    """Short-term residual reversal: minus the residual return from the prior close to P_dec."""
    p, f, s = P_DEC[dec], w.f, w.spy
    return -resid_interval(w, f[p], _prev(w, f["close"]), s[p], _spy_prev(w, s["close"]))


def rev5d(w: Wide, dec: str) -> np.ndarray:
    """Minus the residual return from the close 5 sessions ago to P_dec."""
    p, f, s = P_DEC[dec], w.f, w.spy
    return -resid_interval(w, f[p], _prev(w, f["close"], 5), s[p], _spy_prev(w, s["close"], 5))


def secrev1d(w: Wide, dec: str) -> np.ndarray:
    """Sector-relative 1-day reversal (no beta): minus (return - leave-one-out sector mean)."""
    p, f, s = P_DEC[dec], w.f, w.spy
    return -resid_interval(w, f[p], _prev(w, f["close"]), s[p], _spy_prev(w, s["close"]), use_beta=False)


def imom(w: Wide, dec: str) -> np.ndarray | None:
    """Intraday momentum (Gao, Han, Li & Zhou 2018), cross-sectional: residual return from the
    prior close to 10:00 predicts the last half hour. Only at the 15:30 decision."""
    if dec != "1530":
        return None
    f, s = w.f, w.spy
    return resid_interval(w, f["p1000"], _prev(w, f["close"]), s["p1000"], _spy_prev(w, s["close"]))


def seas(w: Wide, dec: str) -> np.ndarray | None:
    """Same-window intraday seasonality (Heston, Korajczyk & Sadka 2010): mean residual return of
    the target's own intraday window over the prior 20 sessions (lags 1-20). Intraday only."""
    if dec not in WINDOW:
        return None
    a, b = WINDOW[dec]
    r = resid_interval(w, w.f[b], w.f[a], w.spy[b], w.spy[a])  # each day's window residual
    return rolling_mean_prior(r, LOOKBACK, 10)


def tow(w: Wide, dec: str) -> np.ndarray:
    """Tug of war (Lou, Polk & Skouras 2019): mean intraday (open->close) minus mean overnight
    (prior close->open) return over the prior 20 sessions; intraday returns persist."""
    f = w.f
    with np.errstate(invalid="ignore", divide="ignore"):
        intra = f["close"] / f["open"] - 1
        night = f["open"] / _prev(w, f["close"]) - 1
    return rolling_mean_prior(intra - night, LOOKBACK, 10)


def mom12_1(w: Wide, dec: str) -> np.ndarray:
    """12-1 month momentum: close d-21 / close d-252 - 1."""
    c = w.f["close"]
    with np.errstate(invalid="ignore", divide="ignore"):
        return _prev(w, c, 21) / _prev(w, c, 252) - 1


def indmom(w: Wide, dec: str) -> np.ndarray:
    """Industry momentum (Moskowitz & Grinblatt 1999): equal-weight mean 6-month return
    (close d-127 -> d-1) of the sector's members that day, given to every member."""
    c = w.f["close"]
    with np.errstate(invalid="ignore", divide="ignore"):
        r = _prev(w, c, 1) / _prev(w, c, 127) - 1
    out = np.full(r.shape, np.nan)
    ok = w.member & np.isfinite(r)
    for s in np.unique(w.sector):
        if s < 0:
            continue
        cols = w.sector == s
        v = np.where(ok[:, cols], r[:, cols], 0.0)
        n = ok[:, cols].sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            m = v.sum(1) / n
        out[:, cols] = np.where(n[:, None] >= 3, m[:, None], np.nan)
    return out


def lowvol(w: Wide, dec: str) -> np.ndarray:
    """Low volatility: minus the std of daily returns over the prior 60 sessions (>= 40)."""
    c = w.f["close"]
    with np.errstate(invalid="ignore", divide="ignore"):
        r = c / _prev(w, c) - 1
    return -rolling_std_prior(r, 60, 40)


def lowbeta(w: Wide, dec: str) -> np.ndarray:
    """Low beta (betting against beta): minus the 60-session beta (strictly before d)."""
    return -ensure_beta(w)


def abvol(w: Wide, dec: str) -> np.ndarray:
    """Abnormal volume (Gervais, Kaniel & Mingelgrin 2001): log of today's volume up to the
    decision over the mean of the same window's volume in the prior 20 sessions (>= 10)."""
    v = w.f[V_DEC[dec]]
    base = rolling_mean_prior(v, LOOKBACK, 10)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.log(v / base)
    out[~np.isfinite(out)] = np.nan
    return out


# ------------------------------------------------------------------------------------------------
# post-earnings drift (EDGAR 8-K Item 2.02)
# ------------------------------------------------------------------------------------------------
DEC_MINUTE = {"0945": 585, "1530": 930, "close": 955}


def earnings_events(w: Wide, events: dict[str, np.ndarray]) -> pd.DataFrame:
    """Per earnings 8-K: symbol column, base session index (last close strictly before acceptance),
    first session whose close is after it ("post"), and the acceptance minute in that day's terms.
    events[sym] = sorted UTC datetime64 acceptance times."""
    days = pd.DatetimeIndex(pd.to_datetime(w.days)).tz_localize("America/New_York")
    early = ~np.isfinite(w.spy["p1530"]) & np.isfinite(w.spy["close"])  # 13:00 closes have no 15:30 price
    close_ts = (days + pd.to_timedelta(np.where(early, 13 * 60, 16 * 60), unit="min")).as_unit("ns")
    rows = []
    for j, sym in enumerate(w.syms):
        ev = events.get(sym)
        if ev is None or len(ev) == 0:
            continue
        t = pd.DatetimeIndex(pd.to_datetime(ev, utc=True)).tz_convert("America/New_York").as_unit("ns")
        # "post" = the first session whose close is strictly after the filing
        post = np.searchsorted(close_ts.asi8, t.asi8, side="right")
        for k in range(len(t)):
            p = int(post[k])
            if p >= len(days) or p == 0:
                continue
            rows.append({"col": j, "post": p, "base": p - 1, "t": t[k]})
    return pd.DataFrame(rows)


def pead(w: Wide, dec: str, ev: pd.DataFrame | None) -> np.ndarray:
    """Beta-adjusted reaction to the latest earnings 8-K accepted before the decision time:
    return from the last close before the filing to the first close after it (to P_dec if that
    close has not happened yet), minus beta x SPY's return over the same span. Live for
    PEAD_DAYS sessions after the first post-filing close; 0 for names without a live event."""
    out = np.where(w.member, 0.0, np.nan)
    if ev is None or ev.empty:
        return out
    beta = ensure_beta(w)
    p = w.f[P_DEC[dec]]
    sp = w.spy[P_DEC[dec]]
    c, sc = w.f["close"], w.spy["close"]
    mdec = DEC_MINUTE[dec]
    days = pd.DatetimeIndex(pd.to_datetime(w.days)).tz_localize("America/New_York")
    for r in ev.sort_values("t").itertuples(index=False):
        j, b, q = r.col, r.base, r.post
        # first decision that sees the event: day q if accepted before the decision minute on day q
        dec_ts_q = days[q] + pd.Timedelta(minutes=mdec)
        first = q if r.t < dec_ts_q else q + 1
        last = min(q + PEAD_DAYS - 1, w.D - 1)
        if first > last:
            continue
        bt = beta[b, j] if np.isfinite(beta[b, j]) else 1.0
        for d in range(first, last + 1):
            if not w.member[d, j]:
                continue
            if d == q:  # the post-event close is not known yet at this decision
                if not (np.isfinite(p[d, j]) and np.isfinite(c[b, j])):
                    continue
                val = (p[d, j] / c[b, j] - 1) - bt * (sp[d] / sc[b] - 1)
            else:
                val = (c[q, j] / c[b, j] - 1) - bt * (sc[q] / sc[b] - 1)
            if np.isfinite(val):
                out[d, j] = val  # later events overwrite earlier ones (sorted by time)
    return out


# ------------------------------------------------------------------------------------------------
RAW = {
    "rev1d": rev1d, "rev5d": rev5d, "secrev1d": secrev1d, "imom": imom, "seas": seas, "tow": tow,
    "mom12_1": mom12_1, "indmom": indmom, "lowvol": lowvol, "lowbeta": lowbeta, "abvol": abvol,
}


def compute(w: Wide, dec: str, names: list[str], earn: pd.DataFrame | None = None) -> dict[str, np.ndarray]:
    """Ranked signals ([-0.5, 0.5] within each day, members only) for one decision time."""
    out = {}
    for n in names:
        raw = pead(w, dec, earn) if n == "pead" else RAW[n](w, dec)
        if raw is None:
            continue
        out[n] = rank_cs(raw, w.member)
    return out


__all__ = ["DECISIONS", "compute", "earnings_events", "residual", "RAW"]
