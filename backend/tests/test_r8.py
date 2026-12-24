"""R8 (#72): point-in-time S&P 500, the minute archive, fast labels and behaviour features."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from daytrader.research import universe_sp500 as u

NY = "America/New_York"

HIST = """# test history
ticker,company,start_date,end_date,sector,sector_source
AAA,Alpha,2010-01-04,,Information Technology,snapshot
BBB,Beta,2010-01-04,2018-06-01,Energy,snapshot
CCC,Gamma,2018-06-01,,Health Care,snapshot
FB,Facebook,2013-12-23,2022-06-09,Communication Services,snapshot
META,Meta Platforms,2022-06-09,,Communication Services,snapshot
DDD,Delta,2012-01-03,2015-03-02,Utilities,snapshot
DDD,Delta again,2019-01-02,2020-01-02,Utilities,snapshot
"""


@pytest.fixture
def hist(tmp_path):
    p = tmp_path / "h.csv"
    p.write_text(HIST)
    u.load_history.cache_clear()
    h = u.load_history(str(p))
    yield h
    u.load_history.cache_clear()


# --- point-in-time membership ----------------------------------------------------------------
def test_members_on_point_in_time(hist):
    assert u.members_on(date(2018, 5, 31), hist) == ["AAA", "BBB", "FB"]
    assert u.members_on(date(2018, 6, 1), hist) == ["AAA", "CCC", "FB"]  # end date is exclusive
    assert u.members_on(date(2022, 6, 8), hist) == ["AAA", "CCC", "FB"]
    assert u.members_on(date(2022, 6, 9), hist) == ["AAA", "CCC", "META"]
    assert "DDD" in u.members_on(date(2019, 6, 3), hist) and "DDD" not in u.members_on(date(2020, 1, 2), hist)


def test_no_future_member_on_any_day(hist):
    for d in pd.bdate_range("2014-01-01", "2026-09-30")[::7]:
        d = d.date()
        for t in u.members_on(d, hist):
            assert any(s <= d < e for s, e in u.membership_intervals(t, hist)), (t, d)
            assert min(s for s, _ in u.membership_intervals(t, hist)) <= d  # never joins later


def test_committed_history_is_point_in_time():
    h = u.load_history()
    for y in (2016, 2019, 2022, 2025):
        d = date(y, 3, 15)
        m = u.members_on(d, h)
        assert 495 <= len(m) <= 510
        rows = h[h["ticker"].isin(m)]
        assert (rows.groupby("ticker")["start"].min() <= d).all()
    assert "FB" in u.members_on(date(2020, 6, 1), h) and "META" not in u.members_on(date(2020, 6, 1), h)
    assert "META" in u.members_on(date(2023, 6, 1), h) and "FB" not in u.members_on(date(2023, 6, 1), h)
    assert set(h["sector"]) <= set(u.SECTORS)


def test_member_mask(hist):
    syms = pd.Series(["BBB", "BBB", "CCC", "CCC"])
    days = pd.Series([date(2018, 5, 31), date(2018, 6, 1), date(2018, 5, 31), date(2018, 6, 1)])
    assert u.member_mask(syms, days, hist).tolist() == [True, False, False, True]


# --- sector lookup -------------------------------------------------------------------------
def test_sector_lookup(hist):
    assert u.sector_of("BBB", history=hist) == "Energy"
    assert u.sector_of("BBB", date(2017, 1, 3), hist) == "Energy"
    assert u.sector_of("BBB", date(2019, 1, 3), hist) is None  # not a member then
    assert u.sector_of("ZZZ", history=hist) is None
    assert u.normalise_sector("Telecommunication Services") == "Communication Services"
    h = u.load_history()
    assert u.sector_of("AAPL", date(2020, 1, 2), h) == "Information Technology"
    assert u.sector_of("JPM", history=h) == "Financials"
    assert u.sector_of("FB", date(2020, 1, 2), h) == "Communication Services"


def test_asof_inside_membership(hist):
    assert u.asof_for("FB", date(2020, 1, 1), date(2020, 12, 31), hist) == date(2020, 12, 31)
    assert u.asof_for("FB", date(2022, 1, 1), date(2022, 12, 31), hist) == date(2022, 6, 8)
    assert u.asof_for("META", date(2021, 1, 1), date(2021, 12, 31), hist) == date(2022, 6, 9)
    assert u.asof_for("BBB", date(2018, 1, 1), date(2018, 12, 31), hist) == date(2018, 5, 31)


# --- the archive refuses post-2023 dates ------------------------------------------------------
def test_archive_refuses_after_2023(tmp_path, monkeypatch):
    from daytrader.data import historical as h

    with pytest.raises(ValueError, match="archive ends"):
        h.get_bars_archive("AAPL", date(2023, 12, 1), date(2024, 1, 2))
    with pytest.raises(ValueError, match="archive ends"):
        h.archive_path("AAPL", 2024)
    with pytest.raises(ValueError, match="archive ends"):
        h.archive_session_closes(date(2023, 1, 1), date(2026, 10, 1))


def test_archive_reads_symbol_year_files(tmp_path, monkeypatch):
    from daytrader.config import get_settings
    from daytrader.data import historical as h

    monkeypatch.setattr(get_settings(), "cache_dir", tmp_path)
    days = [date(2019, 12, 30), date(2019, 12, 31), date(2020, 1, 2)]
    monkeypatch.setattr(h, "archive_session_closes", lambda s, e: {d: h.time(16, 0) for d in days if s <= d <= e})
    for y in (2019, 2020):
        idx = pd.DatetimeIndex([pd.Timestamp(f"{d} 09:30", tz=NY) for d in days if d.year == y])
        f = pd.DataFrame({c: 1.0 for c in h.COLS}, index=idx)
        p = h.archive_path("XYZ", y)
        p.parent.mkdir(parents=True, exist_ok=True)
        f.to_parquet(p)
    out = h.get_bars_archive("XYZ", date(2019, 12, 31), date(2020, 1, 2))
    assert list(out.index.date) == [date(2019, 12, 31), date(2020, 1, 2)]


def test_r8_never_loads_holdout():
    from daytrader.research import r8

    with pytest.raises(ValueError, match="holdout"):
        r8.load_bars("SPY", date(2026, 9, 1), date(2026, 10, 1))


def test_rate_limiter_window():
    from daytrader.data.historical import RateLimiter

    rl = RateLimiter(5)
    for _ in range(5):
        rl.wait()
    assert len(rl.calls) == 5


# --- fast labels match the reference implementation -----------------------------------------
def _walk(n_days=6, seed=0):
    rng = np.random.default_rng(seed)
    frames = []
    for d in pd.bdate_range("2021-03-01", periods=n_days):
        idx = pd.date_range(f"{d.date()} 09:30", periods=390, freq="1min", tz=NY)
        c = 100 * np.exp(np.cumsum(rng.normal(0, 0.0015, 390)))
        o = np.r_[c[0], c[:-1]] * (1 + rng.normal(0, 0.0005, 390))
        hi = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.0007, 390)))
        lo = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.0007, 390)))
        frames.append(pd.DataFrame({"open": o, "high": hi, "low": lo, "close": c, "volume": 1e4}, index=idx))
    from daytrader.indicators import prepare

    return prepare(pd.concat(frames))


def test_fast_labels_match_reference():
    from dataclasses import replace

    from daytrader.backtest import simulate_fill
    from daytrader.costs import DEFAULT_COST
    from daytrader.ml.labeling import label_setup
    from daytrader.research.baseline import random_baseline
    from daytrader.research.r8 import FastLabeler
    from daytrader.strategies.base import Setup

    df = _walk()
    lab = FastLabeler(df)
    rng = np.random.default_rng(1)
    n_checked = 0
    for k in range(400):
        i = int(rng.integers(0, len(df) - 1))
        e = float(df["close"].iat[i])
        side = "long" if k % 2 else "short"
        sign = 1 if side == "long" else -1
        risk = e * float(rng.uniform(0.0005, 0.01))
        s = Setup("T", "x", side, df.index[i], e, e - sign * risk, e + sign * risk * float(rng.uniform(0.5, 3)),
                  features={"atr_pct": float(df["atr_pct"].iat[i])})
        ref = label_setup(s, df)
        g = lab.gross_r(i, s)
        assert (ref is None) == (g is None)
        if ref is not None:
            assert g[0] == ref.outcome and g[1] == pytest.approx(ref.r_multiple) and g[2] == ref.bars_held
        bps = DEFAULT_COST.slippage_bps(s.features["atr_pct"])
        f = simulate_fill(s, df, slippage_bps=bps)
        net, out, skip, _ = lab.net_r(i, s, DEFAULT_COST)
        if isinstance(f, str):
            assert skip == f
        else:
            assert out == f.outcome and net == pytest.approx(f.pnl_per_share / s.risk_per_share)
            n_checked += 1
        r1, r2 = np.random.default_rng(k), np.random.default_rng(k)
        a = random_baseline(replace(s), df, DEFAULT_COST, r1, draws=3)
        b = lab.baseline(i, s, DEFAULT_COST, r2, draws=3)
        assert (np.isnan(a) and np.isnan(b)) or a == pytest.approx(b)
    assert n_checked > 200


# --- behaviour features are causal ------------------------------------------------------------
def test_behaviour_features_causal():
    from daytrader.research.r8 import behaviour_daily

    df = _walk(n_days=150, seed=3)
    spy = _walk(n_days=150, seed=4)
    from daytrader.research.r8 import daily_from_minutes

    spy_d = daily_from_minutes(spy)
    full = behaviour_daily(df, spy_d, n=40)
    days = sorted(set(df.index.date))
    for t in (days[70], days[100], days[149]):
        # (1) truncating everything after t leaves the value on t unchanged
        cut = behaviour_daily(df[df.index.date <= t], spy_d, n=40)
        pd.testing.assert_series_equal(full.loc[t], cut.loc[t])
        # (2) scrambling day t itself does not change the value on t (only PRIOR days are used)
        bumped = df.copy()
        m = bumped.index.date == t
        bumped.loc[m, ["open", "high", "low", "close"]] *= 1.37
        bumped.loc[m, "high"] *= 1.05
        pd.testing.assert_series_equal(behaviour_daily(bumped, spy_d, n=40).loc[t], full.loc[t])
    assert full.loc[days[149]].notna().all()


def test_own_netr_uses_prior_days_only():
    from daytrader.research.r8 import own_netr

    days = [date(2020, 1, 1) + pd.Timedelta(days=k) for k in range(30)]
    ds = pd.DataFrame({"symbol": "A", "strategy": "orb", "day": [d for d in days for _ in (0, 1)],
                       "net_r": np.arange(60, dtype=float)})
    v = own_netr(ds, window="250D", min_n=4)
    assert v.iloc[:4].isna().all()  # days 0-1 have < 4 prior setups
    # day 2: prior setups 0..3 -> mean 1.5, same for both same-day rows
    assert v.iloc[4] == pytest.approx(1.5) and v.iloc[5] == pytest.approx(1.5)
    ds2 = ds.copy()
    ds2.loc[ds2["day"] == days[10], "net_r"] = 1e6  # today's outcome never leaks into today's value
    assert own_netr(ds2, "250D", 4)[ds2["day"] == days[10]].tolist() == v[ds["day"] == days[10]].tolist()


def test_orb_follow_through():
    from daytrader.research.r8 import orb_follow_through

    from .conftest import make_day

    up = make_day("2021-03-01", [100] * 15 + [100.5] * 10 + [101] * 365, spread=0.05)
    fail = make_day("2021-03-02", [100] * 15 + [100.5] * 10 + [99.5] * 365, spread=0.05)
    from daytrader.indicators import prepare

    ft = orb_follow_through(prepare(pd.concat([up, fail])))
    assert ft.tolist() == [1.0, 0.0]


def test_bonferroni_bar():
    from daytrader.research.exp_r8 import adjusted_lower

    v = np.r_[np.full(500, 0.1), np.full(500, -0.05)]
    days = np.repeat(np.arange(100), 10)
    lo1 = adjusted_lower(v, days, n_tests=1)
    lo300 = adjusted_lower(v, days, n_tests=300)
    assert lo300 < lo1 < v.mean()


def test_grid_setups_match_naive_scan():
    from daytrader.indicators import add_opening_range
    from daytrader.research.r8 import FLOOR, grid_setups
    from daytrader.strategies import OpeningRangeBreakout
    from daytrader.strategies.orb import ORBParams
    from daytrader.strategies.stops import StopParams, WiderStops

    df = _walk(n_days=40, seed=7)
    rng = np.random.default_rng(0)
    df["volume"] = rng.lognormal(9, 0.8, len(df))
    from daytrader.indicators import add_relative_volume

    add_relative_volume(df)
    start = df.index[390 * 12]
    n = 0
    for L in (5, 15, 30):
        add_opening_range(df, L)
        fast = grid_setups(df, "T", start, L, rvols=(0.8, 1.2, 1.5))
        for t, got in fast.items():
            ref = WiderStops(OpeningRangeBreakout(ORBParams(or_minutes=L, min_rel_volume=t)),
                             StopParams(max_cost_r=FLOOR, target="scale")).scan(df, "T", start=start)
            assert [(s.timestamp, s.side, s.stop, s.target) for s in got] == [(s.timestamp, s.side, s.stop, s.target) for s in ref]
            n += len(ref)
    assert n > 10
