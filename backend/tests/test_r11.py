"""R11: linked-stock signals, step B's random peers, hedged baskets, the pairs test and the gates.
Synthetic data only."""

from __future__ import annotations

import math
from datetime import date

import numpy as np
import pandas as pd
import pytest

from daytrader.research import exp_r11 as X
from daytrader.research import links as K
from daytrader.research import panel as P
from daytrader.research import portfolio as PF
from daytrader.research import r11 as R
from daytrader.research import signals as S

NY = "America/New_York"
GROUP = 11  # a name and its 10 natural peers


# ------------------------------------------------------------------------------------------------
# synthetic market: 12 groups of 11 linked names in 6 sectors
# ------------------------------------------------------------------------------------------------
def make_wide(D: int = 340, N: int = 132, seed: int = 0, kind: str = "noise") -> P.Wide:
    rng = np.random.default_rng(seed)
    days = np.array([d.date() for d in pd.bdate_range("2016-01-04", periods=D)])
    w = P.Wide(days=days, syms=[f"S{j:03d}" for j in range(N)])
    group = np.arange(N) // GROUP
    w.sector = group % 6
    m = rng.normal(0, 0.01, D)
    g = rng.normal(0, 0.01, (D, group.max() + 1))[:, group]
    beta = rng.uniform(0.6, 1.4, N)
    eps = rng.normal(0, 0.008, (D, N))
    if kind == "leadlag":  # half of each group reacts to the group's news a day late
        late = (np.arange(N) % GROUP) % 2 == 1
        g = np.where(late, 0.3 * g + 0.7 * np.vstack([np.zeros((1, N)), g[:-1]]), g)
        eps *= 0.5
    if kind == "gap":  # the distance from the group closes at 15% a day
        gap = np.zeros((D, N))
        for d in range(1, D):
            gap[d] = 0.85 * gap[d - 1] + eps[d]
        eps = np.diff(gap, axis=0, prepend=0)
    logp = np.cumsum(beta * m[:, None] + g + eps, 0)
    close, spy = 50 * np.exp(logp), 300 * np.exp(np.cumsum(m))
    for col in P.SNAP_COLS:
        if col.startswith(("vol", "n_bars")):
            w.f[col], w.spy[col] = np.full((D, N), 1e5), np.full(D, 1e7)
        elif col.startswith("atr"):
            w.f[col], w.spy[col] = rng.uniform(0.02, 0.4, (D, N)), np.full(D, 0.03)
        else:
            k = 0.0 if col == "close" else 0.0005
            w.f[col], w.spy[col] = close * np.exp(rng.normal(0, k, (D, N))), spy * np.exp(rng.normal(0, k, D))
    w.member = np.ones((D, N), bool)
    return w


def ts(w: P.Wide, d: int, hhmm: str) -> pd.Timestamp:
    return pd.Timestamp(f"{w.days[d]} {hhmm}", tz=NY)


def events(w: P.Wide, filings: dict[str, list[pd.Timestamp]]) -> pd.DataFrame:
    return S.earnings_events(w, {s: np.array([t.tz_convert("UTC").tz_localize(None).asm8 for t in v])
                                 for s, v in filings.items()})


@pytest.fixture
def short_periods(monkeypatch):
    """Periods that fit a 700-session sample starting 2016-01-04."""
    monkeypatch.setattr(X, "PERIODS", {"discovery": ("2016-01-04", "2017-12-29"), "check": ("2018-01-02", "2018-04-30"),
                                       "confirm": ("2018-05-01", "2018-08-31")})


# ------------------------------------------------------------------------------------------------
# registration, formations, periods
# ------------------------------------------------------------------------------------------------
def test_cells_match_the_registration():
    assert len(X.cells()) == len(set(X.cells())) == X.N_CELLS == 16
    assert {s for s, _ in X.cells()} == set(X.SIGNALS) and {h for _, h in X.cells()} == set(X.HORIZONS)
    assert set(X.PEER_SIGNALS) == set(X.SIGNALS) - {"pcagap", "rev5d"}


def test_formation_days_first_session_of_month_with_full_window():
    days = make_wide(N=22).days
    f = K.formation_days(days)
    assert f[0] >= X.FORM_WINDOW
    for i in f:
        assert days[i].month != days[i - 1].month
    first_all = [i for i in range(1, len(days)) if days[i].month != days[i - 1].month and i >= X.FORM_WINDOW]
    assert list(f) == first_all
    fidx = K.formation_index(len(days), f)
    assert fidx[f[0] - 1] == -1 and fidx[f[0]] == 0 and fidx[f[1] - 1] == 0 and fidx[f[1]] == 1


def test_target_windows_and_books_stay_inside_the_period():
    days = np.array([d.date() for d in pd.bdate_range("2016-01-04", "2026-09-30")])
    w = P.Wide(days=days, syms=[])
    for period, (_, b) in X.PERIODS.items():
        for h, k in X.HORIZONS.items():
            idx = R.period_days(w, period, h)
            assert w.days[idx[-1] + k] <= date.fromisoformat(b)
            assert idx[-1] + k == np.flatnonzero(days <= date.fromisoformat(b))[-1]
        first, last = R.book_span(w, period)
        assert days[last] <= date.fromisoformat(b)
    assert days[R.book_span(w, "discovery")[0]] == date(2017, 2, 1)


def test_state_refuses_holdout_days():
    w = make_wide(D=30, N=22)
    w.days = np.array([d.date() for d in pd.bdate_range("2026-09-01", periods=30)])
    with pytest.raises(RuntimeError):
        R.build_state(w, None)


def test_forward_target_horizons():
    w = make_wide(D=120, N=22)
    y = R.forward_target(w, "d21")
    c, s = w.f["close"], w.spy["close"]
    x = c[81] / c[60] - 1 - w.f["beta"][60] * (s[81] / s[60] - 1)
    peers = (w.sector == w.sector[3]) & (np.arange(w.N) != 3)
    assert y[60, 3] == pytest.approx(x[3] - x[peers].mean())
    assert np.isnan(y[-21:]).all() and np.isfinite(y[-22]).all()
    np.testing.assert_allclose(R.forward_target(w, "d5"), P.target(w, "d5"))


# ------------------------------------------------------------------------------------------------
# peers
# ------------------------------------------------------------------------------------------------
def test_peers_exclude_self_duplicates_nonmembers_and_short_histories():
    w = make_wide()
    F = K.formation_days(w.days)[0]
    rng = np.random.default_rng(1)
    for f in ("close", "p1555"):  # S001 is a second share class of S000
        w.f[f][:, 1] = w.f[f][:, 0] * np.exp(rng.normal(0, 0.0002, w.D))
    w.member[F, 2] = False
    w.member[F + 1:, 2] = True
    w.f["close"][: F - 150, 3] = np.nan
    fm = K.build_formations(w)
    assert fm.days[0] == F
    assert not fm.cand[0, [2, 3]].any() and (fm.peers[0, [2, 3]] == -1).all()
    for j in np.flatnonzero(fm.cand[0]):
        p = fm.peers[0, j]
        assert j not in p and len(set(p)) == 10 and not {2, 3} & set(p)
    assert 1 not in fm.peers[0, 0] and 0 not in fm.peers[0, 1]
    assert set(fm.peers[0, 20]) == set(range(11, 22)) - {20}  # an untouched group finds itself
    pairs = {tuple(p) for p in fm.pairs[0]}
    assert (0, 1) not in pairs and len(pairs) == X.N_PAIRS
    assert all(a < b and w.sector[a] == w.sector[b] and fm.cand[0, [a, b]].all() for a, b in pairs)
    assert fm.cand[1, 2]  # eligible again at the next formation


def test_pairwise_corr_matches_pandas_with_gaps():
    rng = np.random.default_rng(2)
    u = rng.normal(0, 0.01, (252, 6)) + rng.normal(0, 0.01, (252, 1))
    u[rng.random(u.shape) < 0.05] = np.nan
    u[:60, 5] = np.nan
    c = K.pairwise_corr(u, 200)
    exp = pd.DataFrame(u).corr(min_periods=200).to_numpy()
    np.testing.assert_allclose(c, exp, atol=1e-12)
    assert np.isnan(c[0, 5])


def test_top_peers_ties_go_to_the_lower_column():
    c = np.full((14, 14), 0.5)
    c[0, 13] = 0.6
    c[0, 1] = 0.95  # exactly the limit is excluded
    assert list(K.top_peers(c)[0]) == [13, 2, 3, 4, 5, 6, 7, 8, 9, 10]


def test_peer_mean_needs_five_finite_peers():
    x = np.arange(12, dtype=float)[None].repeat(3, 0)
    peers = np.full((1, 12, 10), -1)
    peers[0, 0, :6] = [1, 2, 3, 4, 5, 6]
    peers[0, 1, :4] = [2, 3, 4, 5]
    x[1, 1] = np.nan
    x[2, [1, 2]] = np.nan
    m = K.peer_mean(x, np.array([0, 0, 0]), peers)
    assert m[0, 0] == 3.5 and m[1, 0] == 4.0 and np.isnan(m[2, 0]) and np.isnan(m[:, 1]).all()
    assert np.isnan(K.peer_mean(x, np.array([-1, -1, -1]), peers)).all()


def test_random_peers_are_other_members_of_the_sector():
    w = make_wide()
    w.member[:, 7] = False
    fm = K.build_formations(w)
    t = K.random_peers(w, fm, np.random.default_rng(3))
    for k in range(len(fm.days)):
        for j in range(w.N):
            if not fm.cand[k, j]:
                assert (t[k, j] == -1).all()
                continue
            assert len(set(t[k, j])) == 10 and j not in t[k, j] and 7 not in t[k, j]
            assert (w.sector[t[k, j]] == w.sector[j]).all()
    assert not np.array_equal(t, K.random_peers(w, fm, np.random.default_rng(4)))


# ------------------------------------------------------------------------------------------------
# signal values
# ------------------------------------------------------------------------------------------------
def test_peer_signals_by_hand():
    w = make_wide()
    st = R.build_state(w, None, X.PEER_SIGNALS)
    fm, d = st["fm"], K.formation_days(w.days)[1] + 3
    c, p, s, sp, b = w.f["close"], w.f["p1555"], w.spy["close"], w.spy["p1555"], w.f["beta"]

    def x(n):
        return p[d] / c[d - n] - 1 - b[d] * (sp[d] / s[d - n] - 1)

    def pm(v):
        return np.array([v[fm.peers[1, j]].mean() for j in range(w.N)])

    def rank(v):
        return (pd.Series(v).rank().to_numpy() - 1) / (w.N - 1) - 0.5

    lead = {}
    for n in (1, 5):
        A = np.column_stack([np.ones(w.N), x(n)])
        lead[n] = pm(x(n)) - A @ np.linalg.lstsq(A, pm(x(n)), rcond=None)[0]
    exp = {"peergap5": pm(x(5)) - x(5), "peergap21": pm(x(21)) - x(21), "peerlead1": lead[1], "peerlead5": lead[5],
           "peermom21": pm(x(21))}
    for n, v in exp.items():
        np.testing.assert_allclose(st["sigs"][n][d], rank(v), atol=1e-12, err_msg=n)
    np.testing.assert_array_equal(st["sigs"]["peergap5_nonews"], st["sigs"]["peergap5"])  # no EDGAR file = no news


def test_pca_gap_by_hand():
    w = make_wide()
    w.f["close"][200, 5] = np.nan  # one missing return pair, inside the 60-session window's formation
    forms = K.formation_days(w.days)
    raw = K.pca_gap(w, forms)
    F = forms[1]
    d, j = F + 2, 30
    c = w.f["close"]
    r = c[1:] / c[:-1] - 1
    r = np.vstack([np.full(w.N, np.nan), r])
    win = r[F - 252:F]
    mu, sd = np.nanmean(win, 0), np.nanstd(win, 0, ddof=1)
    Z = np.nan_to_num((win - mu) / sd)
    V = np.linalg.eigh(Z.T @ Z)[1][:, ::-1][:, :15]
    rr = np.vstack([r[d - 59:d], w.f["p1555"][d] / c[d - 1] - 1])
    assert len(rr) == 60
    fac = np.nan_to_num(rr) @ (V / sd[:, None])
    A = np.column_stack([np.ones(60), fac])
    seen = set()
    for j in range(w.N):
        e = rr[:, j] - A @ np.linalg.lstsq(A, rr[:, j], rcond=None)[0]
        cum = np.cumsum(e)
        b, a = np.polyfit(cum[:-1], cum[1:], 1)
        z = cum[1:] - a - b * cum[:-1]
        if 0 < b < math.exp(-1 / 30):
            s = (cum[-1] - a / (1 - b)) / (z.std(ddof=1) / math.sqrt(1 - b * b))
            assert raw[d, j] == pytest.approx(-s, rel=1e-6)
        else:
            assert raw[d, j] == 0.0
        seen.add(raw[d, j] == 0.0)
    assert False in seen
    # a missing return inside the 60 sessions means no signal
    w.f["close"][d - 10, 40] = np.nan
    assert np.isnan(K.pca_gap(w, forms)[d, 40]) and np.isfinite(K.pca_gap(w, forms)[d, 41])


def test_early_close_has_no_decision():
    w = make_wide()
    d = 300
    w.f["p1555"][d] = np.nan
    w.spy["p1555"][d] = np.nan
    st = R.build_state(w, None)
    for n in X.SIGNALS:
        assert np.isnan(st["sigs"][n][d]).all() and np.isfinite(st["sigs"][n][d + 1]).any(), n


def test_nonews_boundaries():
    w = make_wide(D=300, N=22)
    q = 280
    ev = events(w, {"S001": [ts(w, q, "15:54")], "S002": [ts(w, q, "15:55")], "S003": [ts(w, q - 1, "16:05")],
                    "S004": [ts(w, q, "16:05")]})
    m = K.news_mask(w, ev)
    assert list(np.flatnonzero(m[:, 1])) == [q, q + 1, q + 2, q + 3, q + 4]  # seen at 15:55 on the day itself
    assert list(np.flatnonzero(m[:, 2])) == [q + 1, q + 2, q + 3, q + 4]  # first close is q, seen from q+1
    assert list(np.flatnonzero(m[:, 3])) == [q, q + 1, q + 2, q + 3, q + 4]  # overnight filing
    assert list(np.flatnonzero(m[:, 4])) == [q + 1, q + 2, q + 3, q + 4, q + 5]
    assert not m[:, 0].any()


def test_nonews_neutral_only_where_a_signal_exists():
    w = make_wide(D=300)
    q = 280
    w.f["p1555"][q + 1, 1] = np.nan
    st = R.build_state(w, events(w, {"S001": [ts(w, q, "08:00")]}), ("peergap5", "peergap5_nonews"))
    a, b = st["sigs"]["peergap5"], st["sigs"]["peergap5_nonews"]
    assert b[q, 1] == 0.0 and a[q, 1] != 0.0 and np.isnan(b[q + 1, 1]) and b[q + 5, 1] == a[q + 5, 1]
    np.testing.assert_array_equal(np.delete(a, 1, 1), np.delete(b, 1, 1))


# ------------------------------------------------------------------------------------------------
# causality
# ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("offset", [-1, 0, 1, 9])
def test_signals_ignore_everything_after_the_decision(offset):
    """d0 = the last day of a formation, the formation day itself, and days after it."""
    base = make_wide(kind="gap")
    d0 = int(K.formation_days(base.days)[2]) + offset
    filings = {f"S{j:03d}": [ts(base, d, "08:00") for d in range(260 + j % 7, base.D, 20)] for j in range(0, 132, 3)}
    a = R.build_state(base, events(base, filings))
    w = make_wide(kind="gap")
    rng = np.random.default_rng(9)
    for col in w.f:
        w.f[col][d0 + 1:] *= rng.uniform(0.5, 1.5, w.f[col][d0 + 1:].shape)
        w.spy[col][d0 + 1:] *= rng.uniform(0.5, 1.5, w.D - d0 - 1)
    for col in ("close", "high", "low", "vol", "atr_close", "atr_day"):  # after 15:55 on d0
        w.f[col][d0] *= rng.uniform(0.5, 1.5, w.N)
        w.spy[col][d0] *= 1.3
    w.member[d0 + 1:] = rng.random((w.D - d0 - 1, w.N)) < 0.8
    cut = ts(w, d0, "15:55")
    b = R.build_state(w, events(w, {s: [t for t in v if t < cut] for s, v in filings.items()}))
    for n in X.SIGNALS:
        assert np.isfinite(a["sigs"][n][d0]).sum() > 100, n
        np.testing.assert_allclose(b["sigs"][n][: d0 + 1], a["sigs"][n][: d0 + 1], atol=1e-9, err_msg=n)
        assert not np.allclose(b["sigs"][n][d0 + 2], a["sigs"][n][d0 + 2], equal_nan=True), n
    slip = np.zeros((w.D, w.N))
    fa, _ = K.pairs_backtest(base, a["fm"], slip, 253, base.D - 1)
    fb, _ = K.pairs_backtest(w, b["fm"], slip, 253, base.D - 1)
    k = d0 - 1 - 253  # rows up to d0-2 earn closes up to d0-1
    np.testing.assert_allclose(fb["gross"][:k], fa["gross"][:k], atol=1e-12)


# ------------------------------------------------------------------------------------------------
# planted effects and noise
# ------------------------------------------------------------------------------------------------
def _cells(kind: str, short, seed: int = 0) -> tuple[dict, pd.DataFrame]:
    st = R.build_state(make_wide(D=700, seed=seed, kind=kind), None)
    return st, R.step_a(st, log=False).set_index(["signal", "horizon"])


def test_planted_gap_closing_is_found(short_periods):
    st, A = _cells("gap", short_periods)
    for s in ("peergap5", "peergap21", "pcagap"):
        assert A.loc[(s, "d5"), "ic"] > 0.05 and A.loc[(s, "d5"), "survives"], s
    B = R.step_b(st, A.loc[[("peergap5", "d5")]].reset_index(), log=False, draws=10)
    assert B["continues"].all() and B["random_p95"].iloc[0] < B["ic"].iloc[0]


def test_planted_lead_lag_is_found(short_periods):
    _, A = _cells("leadlag", short_periods)
    assert A.loc[("peerlead1", "d5"), "ic"] > 0.03 and A.loc[("peerlead1", "d5"), "survives"]


def test_noise_is_not_found(short_periods):
    """Over several samples: no cell's mean IC is off zero, and Holm lets almost nothing through."""
    runs = [R.step_a(R.build_state(make_wide(D=530, seed=100 + s), None), log=False) for s in range(8)]
    ic = np.array([a["ic"] for a in runs])
    z = ic.mean(0) / (ic.std(0, ddof=1) / math.sqrt(len(runs)))
    assert np.abs(z).max() < 4 and np.abs(ic.mean(0)).max() < 0.03
    assert sum(a["survives"].any() for a in runs) <= 1


def test_fast_ic_equals_daily_ic_with_ties_and_gaps():
    from daytrader.research.r10 import daily_ic

    rng = np.random.default_rng(6)
    y = rng.normal(size=(40, 150))
    sig = np.round(0.2 * y + rng.normal(size=y.shape), 1)  # many ties
    sig[rng.random(y.shape) < 0.1] = np.nan
    y[rng.random(y.shape) < 0.1] = np.nan
    y[3, 5] = y[3, 6]
    sig[7, 60:] = np.nan  # under 100 names: dropped
    want = daily_ic(sig, y, np.arange(40))
    assert len(want) < 40
    assert R.FastIC(y).mean(sig) == pytest.approx(want["ic"].mean(), abs=1e-12)


def test_step_b_uses_the_same_code_as_step_a(short_periods, monkeypatch):
    st, A = _cells("gap", short_periods)
    monkeypatch.setattr(R, "random_peers", lambda w, fm, rng, n: fm.peers)  # "random" = the real peers
    cells = [(s, h) for s, h in X.cells() if s in X.PEER_SIGNALS]
    ics = R.random_peer_ics(st, cells, draws=1)
    np.testing.assert_allclose(ics[0], [A.loc[c, "ic"] for c in cells], atol=1e-12)


def test_step_b_passes_non_peer_cells_through():
    A = pd.DataFrame({"signal": ["pcagap", "rev5d"], "horizon": ["d5", "d21"], "ic": [0.01, 0.02],
                      "survives": [True, False]})
    B = R.step_b({}, A, log=False)
    assert B["signal"].tolist() == ["pcagap"] and B["continues"].all()


def test_shuffle_keeps_the_day_and_breaks_the_names():
    sig = np.random.default_rng(0).normal(size=(5, 50))
    sig[:, :7] = np.nan
    out = R.shuffle_names(sig, np.random.default_rng(1))
    np.testing.assert_array_equal(np.sort(out, 1), np.sort(sig, 1))
    assert np.isnan(out[:, :7]).all() and not np.array_equal(out[:, 7:], sig[:, 7:])


# ------------------------------------------------------------------------------------------------
# dividends, composite, basket
# ------------------------------------------------------------------------------------------------
def test_dividend_factor_multiplies_prices_only():
    w = make_wide(D=50, N=22)
    old = {k: v.copy() for k, v in w.f.items()}
    spy = w.spy["close"].copy()
    f = np.ones((50, 23))
    f[20:, 3], f[30:, -1] = 1.02, 1.01
    R.apply_dividends(w, f)
    for col in P.SNAP_COLS:
        k = 1.02 if col in P.PRICE_COLS else 1.0
        np.testing.assert_allclose(w.f[col][25, 3], old[col][25, 3] * k)
        np.testing.assert_array_equal(w.f[col][:20], old[col][:20])
    np.testing.assert_allclose(w.spy["close"][40], spy[40] * 1.01)
    with pytest.raises(ValueError):
        R.apply_dividends(w, f[:, :-1])
    f[4, 4] = np.nan
    with pytest.raises(ValueError):
        R.apply_dividends(w, f)
    P.ensure_beta(w)
    with pytest.raises(RuntimeError):
        R.apply_dividends(w, np.ones((50, 23)))


def test_composite_missing_rank_counts_as_zero():
    a = np.array([[0.5, 0.1, np.nan, np.nan, -0.5]])
    b = np.array([[0.1, np.nan, -0.4, np.nan, -0.5]])
    # means: 0.30, 0.05, -0.20, none, -0.50
    np.testing.assert_allclose(R.composite([a, b], np.ones((1, 5), bool)), [[0.5, 1 / 6, -1 / 6, np.nan, -0.5]])


def test_basket_score_is_beta_neutral():
    w = make_wide(D=120, N=44)
    P.ensure_beta(w)
    rb = P.rank_cs(w.f["beta"], w.member)
    sc = R.basket_score({"w": w}, P.rank_cs(rb + 0.3 * np.random.default_rng(0).normal(size=rb.shape), w.member))
    assert abs(np.corrcoef(sc[100], rb[100])[0, 1]) < 1e-9 and abs(sc[100].mean()) < 1e-12


def test_run_basket_cap_band_and_hedge(short_periods, monkeypatch):
    w = make_wide(D=700, kind="gap")
    P.ensure_beta(w)
    first, last = R.book_span(w, "check")
    rank = P.rank_cs(np.random.default_rng(1).normal(size=(w.D, w.N)).cumsum(0) + 9.0 * (w.sector == 0), w.member)
    calls = []
    real = PF.pick
    monkeypatch.setattr(PF, "pick", lambda *a, **k: calls.append((a, k, real(*a, **k))) or calls[-1][2])
    df = R.run_basket({"w": w}, rank, "check", 25, 0.40)
    score = R.basket_score({"w": w}, rank)
    assert len(calls) == 2 * (last - first) and len(df) == last - first + 1
    prev = {"long": [], "short": []}
    binding = False
    for i, (a, k, got) in enumerate(calls):
        d, side = first + i // 2, a[5]
        pr = pd.Series(score[d]).rank().to_numpy() / w.N
        stay = [j for j in prev[side] if (pr[j] >= 0.6 if side == "long" else pr[j] <= 0.4)]
        assert k["keep"] == stay and got[: len(stay)] == stay and len(got) == 25
        n = np.bincount(w.sector[got])
        assert n.max() <= 5  # 20% of 25
        binding |= n.max() == 5
        prev[side] = got
    assert binding
    # hedge arithmetic on one mid-sample day, and on the closing day
    b, c, s, i = w.f["beta"], w.f["close"], w.spy["close"], 30
    d = first + i
    book = {x: calls[2 * i + n][2] for n, x in enumerate(("long", "short"))}
    before = {x: calls[2 * i - 2 + n][2] for n, x in enumerate(("long", "short"))}
    r = c[d + 1] / c[d] - 1
    bb = b[d, book["long"]].mean() - b[d, book["short"]].mean()
    bb0 = b[d - 1, before["long"]].mean() - b[d - 1, before["short"]].mean()
    gross = r[book["long"]].mean() - r[book["short"]].mean() - bb * (s[d + 1] / s[d] - 1)
    slip = np.maximum(2.0, 0.1 * w.f["atr_close"][d] * 100)
    traded = [j for x in book for j in set(book[x]) ^ set(before[x])]
    cost = slip[traded].sum() / 25 / 1e4 + abs(bb - bb0) * 1e-4
    row = df.iloc[i]
    assert row["gross"] == pytest.approx(gross) and row["cost"] == pytest.approx(cost)
    assert row["borrow"] == pytest.approx(50e-4 / 252)
    assert row["net"] == pytest.approx(gross - cost - 50e-4 / 252)
    end = df.iloc[-1]
    assert end["gross"] == 0 and end["borrow"] == 0 and end["exits"] == 50


def test_forward_fill_and_total_loss():
    c = np.array([[10.0, 10, 10, np.nan], [11, np.nan, 12, np.nan], [np.nan, 12, np.nan, 5], [13.2, 12, np.nan, 6]])
    f = PF.forward_returns(c)
    np.testing.assert_allclose(f[:, 0], [0.1, 0.0, 0.2, 0.0])  # the gap's whole move is booked on return
    np.testing.assert_allclose(f[:, 1], [0.0, 0.2, 0.0, 0.0])
    np.testing.assert_allclose(f[:, 2], [0.2, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(f[:, 3], [0.0, 0.0, 0.2, 0.0])
    g = PF.forward_returns(c, [2, 0])
    np.testing.assert_allclose(g[:, 2], [0.2, -1.0, 0.0, 0.0])  # last bar on day 1: -100% on day 2
    np.testing.assert_allclose(g[:, 0], f[:, 0])  # still trading on the last session: no loss


def test_rolling_basket_missing_close_options():
    rng = np.random.default_rng(3)
    D, N = 12, 30
    close = 50 * np.exp(np.cumsum(rng.normal(0, 0.01, (D, N)), 0))
    score = np.tile(np.arange(N, dtype=float), (D, 1))
    sector, days = np.arange(N) % 10, np.array([d.date() for d in pd.bdate_range("2020-01-02", periods=D)])
    args = (sector, days, 0.5, PF.Book())
    ok = np.ones((D, N), bool)
    zero = np.zeros((D, N))
    a = PF.rolling_basket(score, ok, close, zero, *args)
    pd.testing.assert_frame_equal(a, PF.rolling_basket(score, ok, close, zero, *args, ffill=True))
    j = N - 1  # always long
    gone = close.copy()
    gone[6:, j] = np.nan
    plain = PF.rolling_basket(score, ok, gone, zero, *args, ffill=True)
    loss = PF.rolling_basket(score, ok, gone, zero, *args, ffill=True, total_loss=[j])
    diff = (loss["gross"] - plain["gross"]).to_numpy()
    np.testing.assert_allclose(diff, np.where(np.arange(D) == 5, -1 / 10, 0))
    # held through a day without decisions: the gap's move is booked when the name trades again
    halt = close.copy()
    halt[6, j] = np.nan
    s2 = score.copy()
    s2[6] = np.nan
    x = PF.rolling_basket(s2, ok, halt, zero, *args, ffill=True)["gross"].to_numpy()
    y = PF.rolling_basket(s2, ok, close, zero, *args, ffill=True)["gross"].to_numpy()
    np.testing.assert_allclose(x[5] - y[5], -(close[6, j] / close[5, j] - 1) / 10)
    np.testing.assert_allclose(x[6] - y[6], (close[7, j] / close[5, j] - close[7, j] / close[6, j]) / 10)
    with pytest.raises(ValueError):
        PF.rolling_basket(score, ok, close, zero, *args, total_loss=[j])


# ------------------------------------------------------------------------------------------------
# pairs
# ------------------------------------------------------------------------------------------------
def test_pair_trades_rules():
    ok = np.ones(30, bool)
    z = np.zeros(30)
    z[2:6] = [2.0, 2.5, 0.4, -0.1]  # opens at exactly 2, closes on the first day past zero
    assert K.pair_trades(z, ok) == [(2, 5, -1, "zero")]
    z = np.full(30, -2.5)  # never converges: 21 sessions, then blocked until |z| < 2
    assert K.pair_trades(z, ok) == [(0, 21, 1, "days")]
    z[23], z[25:] = -1.9, -2.2
    assert K.pair_trades(z, ok) == [(0, 21, 1, "days"), (24, 29, 1, "month")]
    z = np.full(6, 3.0)
    assert K.pair_trades(z, ok) == [(0, 5, -1, "month")]
    z = np.array([0, 0, 0, 3.0])  # nothing opens on the last session before the next formation
    assert K.pair_trades(z, ok) == []
    z = np.array([3.0, -3.0, -3.0, 0.0, 0.0])  # jumps through zero: closes, reopens the next day
    assert K.pair_trades(z, ok) == [(0, 1, -1, "zero"), (2, 3, 1, "zero")]
    z = np.array([3.0, np.nan, 1.0, np.nan, np.nan])  # no price = no decision, but the month end closes it
    assert K.pair_trades(z, ok) == [(0, 4, -1, "month")]
    assert K.pair_trades(np.array([3.0, 3.0, 0.0, 0.0]), np.array([False, True, True, True])) == [(1, 2, -1, "zero")]


def test_pairs_backtest_by_hand():
    """One pair: S000 jumps 10% above S001 at a known day, falls back three days later."""
    rng = np.random.default_rng(8)
    w = make_wide(D=300, N=22)
    F = int(K.formation_days(w.days)[0])
    base = 50 * np.exp(np.cumsum(rng.normal(0, 0.01, w.D)))
    rel = np.exp(0.01 * np.sin(np.arange(w.D)))
    e = F + 4
    rel[e:e + 3] *= 1.10
    rel[e + 3:] *= 0.985
    for f in ("close", "p1555"):
        w.f[f][:, 0], w.f[f][:, 1] = base * rel, base
    nF = len(K.formation_days(w.days))
    none = np.zeros((0, 2), int)
    fm = K.Formations(K.formation_days(w.days), K.formation_index(w.D, K.formation_days(w.days)),
                      np.ones((nF, 22), bool), np.full((nF, 22, 10), -1), [np.array([[0, 1]])] + [none] * (nF - 1))
    slip = np.tile(np.arange(22, dtype=float) + 3.0, (w.D, 1))
    df, tr = K.pairs_backtest(w, fm, slip, F, w.D - 1)
    t = tr.iloc[0]
    assert (t["entry"], t["exit"], t["side"], t["why"]) == (e, e + 3, -1, "zero")  # a is rich: short a, long b
    row = df.set_index("day")
    ca, cb = w.f["close"][:, 0], w.f["close"][:, 1]
    for d in range(e, e + 3):
        want = ((cb[d + 1] / cb[d] - 1) - (ca[d + 1] / ca[d] - 1)) / 100
        assert row.loc[w.days[d], "gross"] == pytest.approx(want, abs=1e-15)
        assert row.loc[w.days[d], "n_open"] == 1
        assert row.loc[w.days[d], "borrow"] == pytest.approx(50e-4 / 252 / 100)
    # both legs pay on the way in and on the way out: (3 + 4) bps on 1/100 of capital each time
    assert row.loc[w.days[e], "cost"] == pytest.approx(7e-4 / 100)
    assert row.loc[w.days[e + 3], "cost"] == pytest.approx(7e-4 / 100)
    assert row.loc[w.days[e], "turnover"] == pytest.approx(2 / 200)
    assert (row.loc[: w.days[e - 1], ["gross", "cost", "borrow"]] == 0).all().all()
    np.testing.assert_allclose(df["net"], df["gross"] - df["cost"] - df["borrow"])
    np.testing.assert_allclose(df["net2x"], df["gross"] - 2 * (df["cost"] + df["borrow"]))
    assert {"day", "gross", "cost", "borrow", "net", "net2x", "turnover", "n_open"} <= set(df)
    assert PF.describe(df)["days"] == len(df)


def test_pairs_are_flat_at_month_end_and_period_end():
    st = R.build_state(make_wide(kind="gap"), None, ("peergap5",))
    w, fm = st["w"], st["fm"]
    df, tr = K.pairs_backtest(w, fm, np.zeros((w.D, w.N)), 260, w.D - 5)
    assert len(tr) > 20 and df["n_open"].iloc[-1] == 0 and tr["exit"].max() <= w.D - 5 and tr["entry"].min() >= 260
    assert (fm.fidx[tr["entry"]] == fm.fidx[tr["exit"]]).all()
    held = np.zeros(w.D)
    for r in tr.itertuples():
        held[r.entry:r.exit] += 1
    np.testing.assert_array_equal(df["n_open"], held[260:w.D - 4])


# ------------------------------------------------------------------------------------------------
# gates, verdict, stages, log
# ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("check", [None, {}, {"days": 0}, {"net_bps": 0.0}, {"net_bps": -0.1}, {"net_bps": float("nan")}])
def test_confirmation_is_refused_without_a_positive_check(check, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("the confirmation period was touched")

    monkeypatch.setattr(R, "run_basket", boom)
    monkeypatch.setattr(R, "pairs_frame", boom)
    with pytest.raises(R.GateClosed):
        R.run_confirm({}, {"name": "x", "k": 25, "band": 0.2, "score": None}, check, log=False)
    with pytest.raises(R.GateClosed):
        R.run_pairs({}, "confirm", check, log=False)


def test_verdict_counts_every_config():
    good = {"net_bps": 3, "net2x_bps": 1, "months_pos": 0.7, "sharpe": 1.8, "sharpe_lo": 0.3, "sr_daily": 1.8 / 252 ** 0.5,
            "days": 690, "skew": 0.0, "kurt": 3.0, "slope": 0.02}
    alone = R.verdict(good, good, [0.05])
    assert alone["pass"] and alone["n_trials"] == 1 and alone["sr_var"] == 0
    many = R.verdict(good, good, [0.0, 0.05, 0.1, -0.05, 0.08])
    assert many["n_trials"] == 5 and many["dsr"] < alone["dsr"]
    assert not R.verdict(good, {**good, "slope": 0.2}, [0.05])["pass"]


@pytest.fixture
def log_file(tmp_path, monkeypatch):
    from daytrader.research import experiments as E

    monkeypatch.setattr(E, "LOG_FILE", tmp_path / "experiments.csv")
    monkeypatch.setattr(R, "random_peer_ics", lambda P_, cells, draws: np.zeros((draws, len(cells))))
    return tmp_path / "experiments.csv"


def test_all_stages_log_each_config_once(short_periods, log_file, monkeypatch):
    monkeypatch.setattr(R, "SHUFFLE_MAX", 0.02)  # the real limit is below the sampling error of this small sample
    st = R.build_state(make_wide(D=700, kind="gap"), None)
    res = R.run_stages(st, "all", progress=lambda m: None)
    log = pd.read_csv(log_file)
    assert not log.duplicated(["experiment", "period"]).any()
    names = log["experiment"]
    assert names.str.startswith("r11-A-").sum() == 16
    assert names.str.startswith("r11-B-").sum() == (~res["B"]["signal"].isin(["pcagap", "rev5d"])).sum()
    disc = log[log["period"].str.startswith("2016")]
    assert disc["experiment"].str.startswith("r11-D-").sum() == len(res["disc"]) == 4 * len(res["finals"])
    assert (names == "r11-pairs").sum() == 2 + ("r11-pairs" in res["confirm"])
    for v in res["verdict"].values():
        assert v["n_trials"] == len(res["disc"]) + 1
    for h, f in res["finals"].items():
        assert f["discovery"]["sharpe"] == res["disc"][res["disc"]["horizon"] == h]["sharpe"].max()
        assert (f["name"] in res["confirm"]) == (res["check"][h]["net_bps"] > 0)
    md = R.report(st, res)
    assert "Step A" in md and "Frozen configs" in md


def test_all_stops_when_the_shuffle_check_fails(short_periods, log_file, monkeypatch):
    monkeypatch.setattr(R, "SHUFFLE_MAX", 0.0)
    res = R.run_stages(R.build_state(make_wide(D=700, kind="gap"), None), "all", progress=lambda m: None)
    assert res["notes"][0].startswith("STOP") and not {"B", "disc", "check", "pairs", "confirm"} & set(res)


def test_single_stage_logs_only_itself_and_noise_stops_at_the_gate(short_periods, log_file):
    st = R.build_state(make_wide(D=700, seed=5), None)
    res = R.run_stages(st, "d", progress=lambda m: None)
    assert not log_file.exists() and not res["finals"] and any("step A" in n for n in res["notes"])
    assert "Gate" in R.report(st, res)
    res = R.run_stages(st, "pairs", progress=lambda m: None)
    assert pd.read_csv(log_file)["experiment"].tolist() == ["r11-pairs"] * 2 and "A" not in res


def test_r10_reproduction_needs_prices_without_dividends():
    with pytest.raises(ValueError):
        R.r10_reproduction({"dividends": True})


def _fake_sources(monkeypatch, D=330):
    """A synthetic snapshot under real tickers; every loader replaced, so nothing real is read."""
    from daytrader.data import daily

    days = [d.date() for d in pd.bdate_range("2016-01-04", periods=D)]
    syms = ["AAPL", "JPM", "MSFT", "XOM", "SPY"]
    rng = np.random.default_rng(0)
    snap = pd.concat([pd.DataFrame({"symbol": s, "day": pd.to_datetime(days), **{c: px for c in P.SNAP_COLS}})
                      for s in syms for px in [50 * np.exp(np.cumsum(rng.normal(0, 0.01, D)))]], ignore_index=True)
    asked = []

    def factor(symbols, dd):
        asked.append((list(symbols), list(dd)))
        f = np.ones((len(dd), len(symbols)))
        f[100:] = 1 + 0.01 * np.arange(1, len(symbols) + 1)
        return f

    monkeypatch.setattr(R, "load_snapshot", lambda: snap.copy())
    monkeypatch.setattr(R, "session_closes", lambda: {d: 960 for d in days})
    monkeypatch.setattr(R, "load_earnings", lambda w: (pd.DataFrame(), {}))
    monkeypatch.setattr(daily, "dividend_factor", factor, raising=False)
    monkeypatch.setattr(R, "KNOWN_BREAKS", set())  # the fake symbols have no real corporate events
    for name in ("EXTRA_BREAKS", "BAD_ROWS"):
        monkeypatch.setattr(X, name, frozenset())
    monkeypatch.setattr(R.neutralise, "__defaults__", (frozenset(),))
    return snap, days, asked


def test_prepare_applies_dividends_before_beta_and_targets(monkeypatch):
    snap, days, asked = _fake_sources(monkeypatch)
    plain = R.prepare(dividends=False, names=("rev5d",), progress=lambda m: None)
    assert not asked and plain["dividends"] is False and set(plain["sigs"]) == {"rev5d"}
    st = R.prepare(progress=lambda m: None)
    assert asked == [(["AAPL", "JPM", "MSFT", "XOM", "SPY"], days)]
    a, b = plain["w"], st["w"]
    np.testing.assert_allclose(b.f["close"][150], a.f["close"][150] * [1.01, 1.02, 1.03, 1.04])
    np.testing.assert_allclose(b.spy["p1555"][150], a.spy["p1555"][150] * 1.05)
    np.testing.assert_array_equal(b.f["close"][:100], a.f["close"][:100])
    np.testing.assert_allclose(b.f["beta"], P.rolling_beta(*P.daily_returns(b)))
    assert not np.allclose(b.f["beta"][120], a.f["beta"][120])
    assert set(st["sigs"]) == set(X.SIGNALS) and set(st["ys"]) == set(X.HORIZONS)


def test_prepare_needs_every_registered_data_fix(monkeypatch):
    _fake_sources(monkeypatch)
    monkeypatch.setattr(X, "EXTRA_BREAKS", frozenset({("AAPL", "1999-01-01")}))
    with pytest.raises(RuntimeError, match="breaks not found"):
        R.prepare(progress=lambda m: None)


def test_neutralise_zeroes_only_that_days_total_return():
    days = np.array([date(2020, 1, 6 + k) for k in range(4)])
    c = np.array([[10.0, 5.0], [11.0, 5.5], [5.0, 6.0], [5.5, 6.6]])
    w = P.Wide(days=days, syms=["AA", "BB"], f={"close": c})
    f = np.ones((4, 3))
    f[2:, 0] = 1.8
    out = R.neutralise(w, f, {("AA", "2020-01-08")})
    tr = c * out[:, :2]
    np.testing.assert_allclose(tr[1:, 0] / tr[:-1, 0], [1.1, 1.0, 1.1])
    np.testing.assert_array_equal(out[:, 1:], f[:, 1:])


def test_run_stage_stops_if_r10_is_not_reproduced(monkeypatch):
    _, _, asked = _fake_sources(monkeypatch)
    monkeypatch.setattr(R, "ic_stats", lambda *a: {"ic": 0.0150})
    md = R.run_stage("all", progress=lambda m: None, log=True)
    assert "STOP: R10 was not reproduced" in md and not asked  # R11's own data was never built
    with pytest.raises(ValueError):
        R.run_stage("c")
