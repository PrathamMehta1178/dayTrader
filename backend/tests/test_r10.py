"""R10 (#75): snapshot/panel causality, residual math, signals, basket accounting, holdout guard."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from daytrader.research import panel as P
from daytrader.research import portfolio as PF
from daytrader.research import signals as S
from daytrader.research import universe_sp500 as u

NY = "America/New_York"


# ------------------------------------------------------------------------------------------------
# synthetic helpers
# ------------------------------------------------------------------------------------------------
def minute_day(day: str, seed: int, close_min: int = 960) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = close_min - 570
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.001, n)))
    o = np.r_[c[0], c[:-1]]
    idx = pd.date_range(f"{day} 09:30", periods=n, freq="1min", tz=NY)
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.0005, "low": np.minimum(o, c) * 0.9995,
                         "close": c, "volume": rng.integers(100, 1000, n).astype(float)}, index=idx)


def synthetic_wide(D: int = 320, N: int = 24, seed: int = 0) -> P.Wide:
    rng = np.random.default_rng(seed)
    days = np.array([d.date() for d in pd.bdate_range("2019-01-02", periods=D)])
    w = P.Wide(days=days, syms=[f"S{j:02d}" for j in range(N)])
    mret = rng.normal(0, 0.01, D)
    beta = rng.uniform(0.5, 1.5, N)
    r = beta[None, :] * mret[:, None] + rng.normal(0, 0.015, (D, N))
    close = 50 * np.exp(np.cumsum(r, 0))
    spy = 300 * np.exp(np.cumsum(mret))

    def intra(base, scale):
        return base * np.exp(rng.normal(0, scale, base.shape))

    for col in P.SNAP_COLS:
        if col in ("vol", "vol_0945", "vol_1530", "vol_1555"):
            w.f[col] = rng.uniform(1e5, 1e6, (D, N))
            w.spy[col] = rng.uniform(1e7, 1e8, D)
        elif col.startswith("atr"):
            w.f[col] = rng.uniform(0.02, 0.2, (D, N))
            w.spy[col] = np.full(D, 0.03)
        elif col == "n_bars":
            w.f[col] = np.full((D, N), 390.0)
            w.spy[col] = np.full(D, 390.0)
        elif col == "close":
            w.f[col] = close
            w.spy[col] = spy
        else:
            w.f[col] = intra(close, 0.004)
            w.spy[col] = intra(spy, 0.002)
    w.member = np.ones((D, N), bool)
    w.member[:40, 0] = False  # joins later
    w.member[200:, 1] = False  # leaves
    w.sector = np.arange(N) % 4
    return w


# ------------------------------------------------------------------------------------------------
# snapshot causality and early closes
# ------------------------------------------------------------------------------------------------
def test_snapshot_prices_use_only_earlier_bars():
    closes = {date(2024, 3, 1): 960}
    df = minute_day("2024-03-01", 1)
    snap = P.snapshot_from_bars(df, closes).iloc[0]
    # price at 09:45 = close of the 09:44 bar; entry p0946 = close of the 09:45 bar
    assert snap["p0945"] == pytest.approx(df.loc["2024-03-01 09:44", "close"], rel=1e-6)
    assert snap["p0946"] == pytest.approx(df.loc["2024-03-01 09:45", "close"], rel=1e-6)
    assert snap["p1555"] == pytest.approx(df.loc["2024-03-01 15:54", "close"], rel=1e-6)
    assert snap["close"] == pytest.approx(df["close"].iloc[-1], rel=1e-6)
    assert snap["vol_0945"] == pytest.approx(df["volume"].iloc[:15].sum())
    # perturbing bars at/after 09:45 leaves every 09:45 field unchanged
    df2 = df.copy()
    late = df2.index.hour * 60 + df2.index.minute >= 585
    df2.loc[late, ["open", "high", "low", "close"]] *= 1.3
    df2.loc[late, "volume"] *= 7
    snap2 = P.snapshot_from_bars(df2, closes).iloc[0]
    for col in ("open", "p0945", "vol_0945", "atr_open"):
        assert snap2[col] == pytest.approx(snap[col], rel=1e-6)
    assert snap2["p1000"] != pytest.approx(snap["p1000"], rel=1e-6)


def test_snapshot_early_close_has_no_late_prices():
    closes = {date(2023, 11, 24): 780}
    snap = P.snapshot_from_bars(minute_day("2023-11-24", 2, close_min=780), closes).iloc[0]
    assert np.isfinite(snap["p1230"]) and np.isnan(snap["p1300"])
    for col in ("p1530", "p1531", "p1555", "vol_1530", "vol_1555", "atr_close"):
        assert np.isnan(snap[col]), col
    assert np.isfinite(snap["close"])


# ------------------------------------------------------------------------------------------------
# holdout guard: no code path reads data on or after 2026-10-01
# ------------------------------------------------------------------------------------------------
def test_dev_files_never_select_holdout(tmp_path, monkeypatch):
    from daytrader import config

    d = tmp_path / "sip_split" / "AAA"
    d.mkdir(parents=True)
    for day in ("2024-01-02", "2026-09-30", "2026-10-01", "2026-12-18"):
        minute_day(day, 3).to_parquet(d / f"{day}.parquet")
    monkeypatch.setattr(config.get_settings(), "cache_dir", tmp_path)
    closes = {date(2024, 1, 2): 960, date(2026, 9, 30): 960, date(2026, 10, 1): 960, date(2026, 12, 18): 960}
    files = [f.name for f in P.dev_files("AAA", closes)]
    assert files == ["2024-01-02.parquet", "2026-09-30.parquet"]
    opened = []
    real = pd.read_parquet
    monkeypatch.setattr(pd, "read_parquet", lambda p, *a, **k: (opened.append(str(p)), real(p, *a, **k))[1])
    bars = P.load_symbol_bars("AAA", closes)
    assert not any("2026-10" in p or "2026-12" in p for p in opened)
    assert bars.index.max().date() == date(2026, 9, 30)


def test_holdout_guards_raise():
    with pytest.raises(RuntimeError):
        P.check_no_holdout([date(2026, 9, 30), date(2026, 10, 1)])
    closes = {date(2026, 10, 1): 960}
    with pytest.raises(RuntimeError):
        P.snapshot_from_bars(minute_day("2026-10-01", 4), closes)
    assert P.LAST_DAY < P.HOLDOUT_START


def test_session_calendar_stops_before_holdout():
    try:
        closes = P.session_closes()
    except (FileNotFoundError, RuntimeError):  # no cache, or no keys to fetch the calendar (CI)
        pytest.skip("no shared cache on this machine")
    assert max(closes) <= P.LAST_DAY and min(closes) >= P.FIRST_DAY


# ------------------------------------------------------------------------------------------------
# beta, residuals, membership
# ------------------------------------------------------------------------------------------------
def test_beta_uses_only_prior_days():
    rng = np.random.default_rng(5)
    rm = rng.normal(0, 0.01, 200)
    r = 1.3 * rm[:, None] + rng.normal(0, 0.002, (200, 3))
    b = P.rolling_beta(r, rm)
    assert np.isnan(b[:40]).all()  # needs 40 prior observations
    assert b[150] == pytest.approx(1.3, abs=0.1)
    r2 = r.copy()
    r2[150:] *= -5  # change day 150 and later
    b2 = P.rolling_beta(r2, rm)
    np.testing.assert_allclose(b2[:151], b[:151])  # beta[150] uses days 90..149 only
    assert not np.allclose(b2[151], b[151])


def test_loo_sector_mean_and_residual():
    x = np.array([[1.0, 2.0, 3.0, 10.0, 20.0]])
    sector = np.array([0, 0, 0, 1, 1])
    valid = np.ones_like(x, bool)
    loo = P.loo_sector_mean(x, valid, sector)
    np.testing.assert_allclose(loo, [[2.5, 2.0, 1.5, 20.0, 10.0]])
    valid[0, 2] = False  # an invalid name is neither a peer nor gets a value
    loo = P.loo_sector_mean(x, valid, sector)
    assert loo[0, 0] == 2.0 and loo[0, 1] == 1.0
    # residual = r - beta * r_m - LOO sector mean of (r - beta * r_m)
    r = np.array([[0.02, 0.01, 0.00, 0.05]])
    rm = np.array([0.01])
    beta = np.array([[1.0, 2.0, 0.5, 1.0]])
    member = np.array([[True, True, True, False]])
    res = P.residual(r, rm, beta, member, np.array([0, 0, 0, 0]))
    xx = r - beta * rm[:, None]
    assert res[0, 0] == pytest.approx(xx[0, 0] - (xx[0, 1] + xx[0, 2]) / 2)
    assert np.isnan(res[0, 3])  # not a member that day


def test_build_wide_membership_is_point_in_time(tmp_path):
    hist = """# t
ticker,company,start_date,end_date,sector,sector_source
AAA,Alpha,2010-01-04,,Energy,s
BBB,Beta,2010-01-04,2024-01-04,Utilities,s
CCC,Gamma,2024-01-04,,Energy,s
"""
    p = tmp_path / "h.csv"
    p.write_text(hist)
    u.load_history.cache_clear()
    h = u.load_history(str(p))
    days = [date(2024, 1, 2), date(2024, 1, 3), date(2024, 1, 4), date(2024, 1, 5)]
    rows = []
    for s in ("AAA", "BBB", "CCC", "SPY"):
        for d in days:
            rows.append({"symbol": s, "day": pd.Timestamp(d), **{c: 1.0 for c in P.SNAP_COLS}})
    w = P.build_wide(pd.DataFrame(rows), {d: 960 for d in days}, history=h)
    u.load_history.cache_clear()
    assert w.syms == ["AAA", "BBB", "CCC"]
    np.testing.assert_array_equal(w.member, [[1, 1, 0], [1, 1, 0], [1, 0, 1], [1, 0, 1]])
    assert list(w.sector) == [u.SECTORS.index("Energy"), u.SECTORS.index("Utilities"), u.SECTORS.index("Energy")]


def test_targets_use_entry_prices():
    w = synthetic_wide()
    r, rm = P.raw_target(w, "i0945")
    np.testing.assert_allclose(r, w.f["p1555"] / w.f["p0946"] - 1)
    r5, _ = P.raw_target(w, "d5")
    np.testing.assert_allclose(r5[10], w.f["close"][15] / w.f["close"][10] - 1)
    assert np.isnan(r5[-5:]).all()  # nothing beyond the last loaded session


# ------------------------------------------------------------------------------------------------
# signals: nothing after the decision time
# ------------------------------------------------------------------------------------------------
LATER_IN_DAY = {
    "0945": ["p0946", "p1000", "p1030", "p1100", "p1130", "p1200", "p1230", "p1300", "p1330", "p1400", "p1430",
             "p1500", "p1530", "p1531", "p1555", "close", "high", "low", "vol", "vol_1530", "vol_1555",
             "atr_1530", "atr_close", "atr_day"],
    "1530": ["p1531", "p1555", "close", "high", "low", "vol", "vol_1555", "atr_close", "atr_day"],
    "close": ["close", "high", "low", "vol", "atr_close", "atr_day"],
}


def _events(w):
    days = pd.DatetimeIndex(pd.to_datetime(w.days)).tz_localize(NY)
    ev = {
        "S03": np.array([(days[100] + pd.Timedelta(hours=16, minutes=5)).tz_convert("UTC").tz_localize(None).asm8]),
        "S05": np.array([(days[150] + pd.Timedelta(hours=12)).tz_convert("UTC").tz_localize(None).asm8]),
    }
    return S.earnings_events(w, ev)


@pytest.mark.parametrize("dec", ["0945", "1530", "close"])
def test_signals_ignore_future_bars(dec):
    w = synthetic_wide()
    names = sorted({"rev1d", "rev5d", "secrev1d", "tow", "mom12_1", "indmom", "lowvol", "lowbeta", "abvol", "pead"}
                   | ({"imom"} if dec == "1530" else set()) | ({"seas"} if dec != "close" else set()))
    base = S.compute(w, dec, names, _events(w))
    d0 = 280
    w2 = synthetic_wide()
    rng = np.random.default_rng(99)
    for col in w2.f:
        if col == "beta":
            continue
        w2.f[col][d0 + 1:] *= rng.uniform(0.5, 1.5, w2.f[col][d0 + 1:].shape)  # every later day
        w2.spy[col][d0 + 1:] *= 1.7
    for col in LATER_IN_DAY[dec]:  # later the same day
        w2.f[col][d0] *= rng.uniform(0.5, 1.5, w2.N)
        w2.spy[col][d0] *= 1.3
    w2.f.pop("beta", None)
    new = S.compute(w2, dec, names, _events(w2))
    for n in names:
        np.testing.assert_allclose(new[n][: d0 + 1], base[n][: d0 + 1], err_msg=n, equal_nan=True)


def test_signal_ranks_are_within_day_and_members_only():
    w = synthetic_wide()
    sig = S.compute(w, "close", ["rev1d"])["rev1d"]
    d = 100
    row = sig[d][np.isfinite(sig[d])]
    assert row.min() == pytest.approx(-0.5) and row.max() == pytest.approx(0.5)
    assert np.isnan(sig[10, 0]) and np.isnan(sig[250, 1])  # not a member on those days


def test_pead_visibility_and_sign():
    w = synthetic_wide()
    ev = _events(w)
    s0945 = S.pead(w, "0945", ev)
    s1530 = S.pead(w, "1530", ev)
    # S03 filed at 16:05 on day 100: invisible on day 100, visible from 09:45 on day 101
    assert s0945[100, 3] == 0.0 and s0945[101, 3] != 0.0
    j = 3
    b = 100
    expected = (w.f["p0945"][101, j] / w.f["close"][b, j] - 1) - w.f["beta"][b, j] * (w.spy["p0945"][101] / w.spy["close"][b] - 1)
    assert s0945[101, j] == pytest.approx(expected)
    # later days use the first post-filing close (day 101), live for 20 sessions
    exp2 = (w.f["close"][101, j] / w.f["close"][b, j] - 1) - w.f["beta"][b, j] * (w.spy["close"][101] / w.spy["close"][b] - 1)
    assert s0945[105, j] == pytest.approx(exp2)
    assert s0945[120, j] == pytest.approx(exp2) and s0945[121, j] == 0.0
    # S05 filed at 12:00 on day 150: not at 09:45 that day, yes at 15:30
    assert s0945[150, 5] == 0.0 and s1530[150, 5] != 0.0


# ------------------------------------------------------------------------------------------------
# basket accounting
# ------------------------------------------------------------------------------------------------
def _toy(D=60, N=40, seed=1):
    rng = np.random.default_rng(seed)
    score = rng.normal(size=(D, N))
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, (D, N)), 0))
    sector = np.arange(N) % 5
    days = np.array([d.date() for d in pd.bdate_range("2020-01-02", periods=D)])
    return score, close, sector, days


def test_pick_sector_cap_and_sides():
    score = np.array([9, 8, 7, 6, 5, 4, 3, 2, 1, 0], float)
    sector = np.array([0, 0, 0, 0, 1, 1, 2, 2, 3, 3])
    L = PF.pick(score, np.ones(10, bool), sector, 4, 3, "long")
    assert L == [0, 1, 2, 4]  # the 4th sector-0 name is skipped
    Sx = PF.pick(score, np.ones(10, bool), sector, 3, 1, "short", exclude=set(L))
    assert Sx == [9, 7, 5]


def test_intraday_basket_dollar_neutral_costs_every_leg_and_borrow_on_shorts():
    score, close, sector, days = _toy()
    D, N = score.shape
    entry = close
    exit_ = close * 1.001
    slip_in = np.full((D, N), 3.0)
    slip_out = np.full((D, N), 2.0)
    book = PF.Book(k=10, cap=3, borrow_bps_year=50.0)
    df = PF.intraday_basket(score, np.ones((D, N), bool), entry, exit_, slip_in, slip_out, sector, days, book)
    assert (df["n_long"] == 10).all() and (df["n_short"] == 10).all()
    assert df["gross"].abs().max() < 1e-12  # same move long and short: dollar-neutral
    # 20 legs x (3 + 2) bps, each leg 1/10 of $1 -> 10 bps of capital
    assert df["cost"].iloc[0] == pytest.approx(10e-4)
    assert df["borrow"].iloc[0] == pytest.approx(50e-4 / 252)  # $1 of shorts, not $2 of gross
    assert df["net2x"].iloc[0] == pytest.approx(-2 * (10e-4 + 50e-4 / 252))


def test_intraday_basket_respects_sector_cap():
    score, close, sector, days = _toy()
    D, N = score.shape
    score[:, sector == 0] += 10  # sector 0 dominates the top
    book = PF.Book(k=10, cap=3)
    picks = PF.pick(score[0], np.ones(N, bool), sector, 10, 3, "long")
    assert sum(sector[j] == 0 for j in picks) == 3
    df = PF.intraday_basket(score, np.ones((D, N), bool), close, close, np.zeros((D, N)), np.zeros((D, N)),
                            sector, days, book)
    assert (df["n_long"] == 10).all()


def test_rolling_basket_band_reduces_turnover_and_costs_only_on_trades():
    score, close, sector, days = _toy(D=120, N=60, seed=3)
    rng = np.random.default_rng(4)
    for d in range(1, len(days)):  # persistent scores so that a band can keep names
        score[d] = 0.8 * score[d - 1] + 0.6 * rng.normal(size=score.shape[1])
    slip = np.full(score.shape, 2.0)
    valid = np.ones(score.shape, bool)
    no_band = PF.rolling_basket(score, valid, close, slip, sector, days, None)
    band = PF.rolling_basket(score, valid, close, slip, sector, days, 0.30)
    assert band["turnover"].mean() < no_band["turnover"].mean()
    assert band["cost"].sum() < no_band["cost"].sum()
    # first day: 20 entries x 2 bps / 10; last day: 20 exits; costs only where names change
    assert band["cost"].iloc[0] == pytest.approx(20 * 2e-4 / 10)
    assert band["cost"].iloc[-1] == pytest.approx(20 * 2e-4 / 10)
    mid = band.iloc[1:-1]
    np.testing.assert_allclose(mid["cost"], (mid["entries"] + mid["exits"]) * 2e-4 / 10)
    assert (band["n_long"].iloc[:-1] == 10).all() and (band["n_short"].iloc[:-1] == 10).all()
    assert band["gross"].iloc[-1] == 0.0 and band["borrow"].iloc[-1] == 0.0  # flat after the last day


def test_rolling_basket_pnl_is_next_close():
    score, close, sector, days = _toy(D=5, N=30)
    df = PF.rolling_basket(score, np.ones(score.shape, bool), close, np.zeros(score.shape), sector, days, None)
    L = PF.pick(score[0], np.ones(30, bool), sector, 10, 3, "long")
    Sx = PF.pick(score[0], np.ones(30, bool), sector, 10, 3, "short", exclude=set(L))
    r = close[1] / close[0] - 1
    assert df["gross"].iloc[0] == pytest.approx(r[L].mean() - r[Sx].mean())


# ------------------------------------------------------------------------------------------------
# statistics
# ------------------------------------------------------------------------------------------------
def test_holm_and_newey_west():
    from daytrader.research.r10 import holm, newey_west_t

    np.testing.assert_allclose(holm(np.array([0.01, 0.04, 0.03])), [0.03, 0.06, 0.06])
    x = np.random.default_rng(0).normal(0.1, 1, 5000)
    m, t = newey_west_t(x, 5)
    assert m == pytest.approx(x.mean()) and 4 < t < 10


def test_deflated_sharpe_penalises_many_trials():
    one = PF.deflated_sharpe(0.1, 750, 0.0, 3.0, 0.002, 1)
    many = PF.deflated_sharpe(0.1, 750, 0.0, 3.0, 0.002, 100)
    assert one > 0.99 and many < one


def test_exp_r10_preregistration_is_consistent():
    from daytrader.research import exp_r10 as X

    assert len(X.cells()) == X.N_CELLS == 43
    assert X.N_BASKET_CONFIGS == 8
    ok, why = X.passes({"net_bps": 1, "months_pos": 0.7, "net2x_bps": 0.5},
                       {"net_bps": 2, "months_pos": 0.65, "net2x_bps": 1, "sharpe": 1.2, "sharpe_lo": 0.1}, 0.97)
    assert ok and not why
    ok, why = X.passes({"net_bps": 1, "months_pos": 0.7, "net2x_bps": -0.5},
                       {"net_bps": 2, "months_pos": 0.65, "net2x_bps": 1, "sharpe": 1.2, "sharpe_lo": 0.1}, 0.97)
    assert not ok and any("2x" in x for x in why)


def test_repair_breaks_back_adjusts_split_mismatch_only():
    rows = []
    for k, (o, c) in enumerate([(50, 50), (51, 51), (153, 154), (155, 155)]):  # x3 jump on day 2
        rows.append({"symbol": "AAA", "day": pd.Timestamp("2017-01-02") + pd.Timedelta(days=k),
                     **{col: float(c) for col in P.SNAP_COLS}, "open": float(o)})
    for k, (o, c) in enumerate([(50, 50), (75, 76)]):  # +50%: a real move, left alone
        rows.append({"symbol": "BBB", "day": pd.Timestamp("2017-01-02") + pd.Timedelta(days=k),
                     **{col: float(c) for col in P.SNAP_COLS}, "open": float(o)})
    df = pd.DataFrame(rows)
    assert P.split_like_jumps(df)["symbol"].tolist() == ["AAA"]
    snap, breaks = P.repair_breaks(df, known={("AAA", "2017-01-04"), ("BBB", "2017-01-03")})
    assert [b[0] for b in breaks] == ["AAA", "BBB"]
    snap, breaks = P.repair_breaks(df, known={("AAA", "2017-01-04")})
    assert [b[0] for b in breaks] == ["AAA"]
    a = snap[snap["symbol"] == "AAA"]
    assert a["close"].iloc[1] == pytest.approx(51 * 153 / 51)  # earlier prices scaled by the ratio
    assert a["vol"].iloc[1] == pytest.approx(51 / 3.0)
    assert a["close"].iloc[2] == pytest.approx(154)
    assert snap[snap["symbol"] == "BBB"]["close"].iloc[0] == 50


def test_book_beta_for_hedge_diagnostic():
    score, close, sector, days = _toy(D=5, N=30)
    beta = np.tile(np.linspace(0.5, 1.5, 30), (5, 1))
    df = PF.intraday_basket(score, np.ones(score.shape, bool), close, close, np.zeros(score.shape),
                            np.zeros(score.shape), sector, days, PF.Book(), beta=beta)
    L = PF.pick(score[0], np.ones(30, bool), sector, 10, 3, "long")
    Sx = PF.pick(score[0], np.ones(30, bool), sector, 10, 3, "short", exclude=set(L))
    assert df["bb"].iloc[0] == pytest.approx(beta[0, L].mean() - beta[0, Sx].mean())
