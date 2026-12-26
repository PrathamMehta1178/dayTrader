from datetime import date

import numpy as np
import pandas as pd
import pytest

from daytrader.research import exp_r14 as E
from daytrader.research import r12, r14


def index_bars(days=60, seed=0, start="2016-01-04", skip=(), short=()):
    """Random minute bars; `skip` = session numbers left out (holidays), `short` = sessions that end at 13:00."""
    rng = np.random.default_rng(seed)
    out, px = [], 100.0
    for k, d in enumerate(pd.bdate_range(start, periods=days)):
        if k in skip:
            continue
        n = 210 if k in short else r12.M
        steps = rng.normal(0, 0.0005, n) + (0.0002 if k % 7 == 3 else 0)
        c = px * np.exp(np.cumsum(steps))
        o = np.r_[px * (1 + rng.normal(0, 0.003)), c[:-1]]
        ix = pd.date_range(f"{d.date()} 09:30", periods=n, freq="min", tz="America/New_York")
        out.append(pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.0002, "low": np.minimum(o, c) * 0.9998, "close": c,
                                 "volume": rng.integers(500, 1500, n).astype(float)}, index=ix))
        px = c[-1]
    return pd.concat(out)


def matrix(**kw):
    return r12.to_matrix(index_bars(**kw))


def vix_for(a):
    days = pd.DatetimeIndex(a["days"])
    return pd.Series(np.arange(len(days), dtype=float) + 10, days)


COLS = [c for c in E.INPUTS]


def test_inputs_ignore_bars_from_10_00_on_and_later_sessions():
    a = matrix()
    k = 40
    base = r14.inputs(a, vix_for(a))
    b = {x: v.copy() for x, v in a.items()}
    rng = np.random.default_rng(5)
    for c in ("open", "high", "low", "close", "volume"):
        b[c][k, r14.FIRST30:] *= rng.uniform(0.5, 1.5, r12.M - r14.FIRST30)
        b[c][k + 1:] *= rng.uniform(0.5, 1.5, b[c][k + 1:].shape)
    v = vix_for(a)
    v.iloc[k:] = rng.uniform(50, 90, len(v) - k)  # today's and later closes must not matter
    after = r14.inputs(b, v)
    pd.testing.assert_frame_equal(base.iloc[: k + 1][COLS], after.iloc[: k + 1][COLS])
    assert base.iloc[k][["gap", "gap_rel", "r30", "r30_rel", "range_rel", "rvol", "adr14", "nr7"]].notna().all()
    assert not np.allclose(r14.unit_and_targets(a)["money"].iloc[k:], r14.unit_and_targets(b)["money"].iloc[k:])


def test_vix_is_the_previous_close():
    a = matrix(days=30)
    days = pd.DatetimeIndex(a["days"])
    v = pd.Series([20.0, 21.0, 99.0], [days[4], days[6], days[7]])
    x = r14.inputs(a, v)["vix"]
    assert np.isnan(x.iloc[4]) and x.iloc[5] == 20.0 and x.iloc[6] == 20.0 and x.iloc[7] == 21.0 and x.iloc[8] == 99.0


def test_event_flags_come_from_the_tables_and_the_calendar():
    a = matrix(days=40, start="2016-03-01")
    x = r14.inputs(a)
    assert x.loc["2016-03-16", "fomc"] == 1 and x.loc["2016-03-16", "cpi"] == 1  # both on the same day that month
    assert x.loc["2016-03-15", "fomc"] == 0
    assert x.loc["2016-03-18", "opex"] == 1 and x["opex"].sum() == 2  # third Fridays of March and April
    assert (x["monday"] == (x.index.day_of_week == 0)).all()


def test_opex_moves_to_the_session_before_a_holiday_friday():
    days = pd.DatetimeIndex([d for d in pd.bdate_range("2022-04-01", "2022-04-29") if d != pd.Timestamp("2022-04-15")])
    assert r14.opex_days(days) == {date(2022, 4, 14)}


def test_holiday_and_short_session_neighbours():
    a = matrix(days=30, skip=(10,), short=(20,))
    days = pd.DatetimeIndex(a["days"])
    h = r14.inputs(a)["holiday"]
    near = {d.date() for d in days[h.to_numpy() == 1]}
    bd = pd.bdate_range("2016-01-04", periods=30)
    assert {bd[9].date(), bd[11].date(), bd[19].date(), bd[21].date()} <= near
    assert bd[5].date() not in near


def test_nr7_flags_the_narrowest_of_seven():
    a = matrix(days=30)
    a["high"][20], a["low"][20] = a["close"][20] * 1.00001, a["close"][20] * 0.99999
    a["high"][20, 1:], a["low"][20, 1:] = a["high"][20, 0], a["low"][20, 0]  # session 20 nearly flat
    x = r14.inputs(a)["nr7"]
    assert x.iloc[21] == 1


def test_unit_skips_short_sessions_and_the_warm_up():
    a = matrix(days=60, short=(45,))
    d = r14.build(a, None, None)
    assert pd.Timestamp(pd.DatetimeIndex(a["days"])[44]) in d.index
    assert pd.DatetimeIndex(a["days"])[45] not in d.index
    assert d.index[0] >= pd.DatetimeIndex(a["days"])[20]  # 20-day volume mean first
    assert d[["gap", "rvol", "adr14", "nr7"]].notna().all().all()


def test_money_target_is_r12_daily():
    a = matrix(days=60)
    t = r12.pooled(a)
    m = r14.unit_and_targets(a, t)["money"]
    pd.testing.assert_series_equal(m, r12.daily(t, a["days"]).set_axis(m.index), check_names=False)


def test_tercile_cutoffs_use_the_fitting_years_only():
    idx = pd.DatetimeIndex([*pd.bdate_range("2020-01-01", periods=300), *pd.bdate_range("2023-01-02", periods=300)])
    x = pd.Series(np.random.default_rng(1).normal(size=600), idx)
    fit = r14.period(idx, "2016-21")
    c = r14.cutoffs(x, fit)
    y = x.copy()
    y[~fit] = 1000.0
    assert r14.cutoffs(y, fit) == c
    t = r14.tiers(x[fit], c)
    assert abs((t == 2).mean() - 1 / 3) < 0.01 and abs((t == 0).mean() - 1 / 3) < 0.01


def trades():
    days = pd.DatetimeIndex(["2022-03-01", "2022-03-02", "2022-03-03"])
    t = pd.DataFrame({"day": [days[0], days[0], days[1], days[2]], "g": [21.0, 11.0, -9.0, 5.0], "offset": [0, 3, 0, 6]})
    return days, t, pd.Series([2, 0, 1], days)


def test_sizing_and_filter_match_hand_worked_numbers():
    days, t, tier = trades()
    s = r14.use_daily(t, days, tier, E.SIZES["sizing"])
    # day 1: 2x on (21 - 1) and (11 - 1) bps, split over ten clocks; day 2: 0.5x on -10; day 3: 1x on +4
    assert s.tolist() == pytest.approx([2 * 30 / 10, 0.5 * -10 / 10, 4 / 10])
    f = r14.use_daily(t, days, tier, E.SIZES["filter"])
    assert f.tolist() == pytest.approx([3.0, 0.0, 0.0])
    e = r12.daily(t, days)
    assert e.tolist() == pytest.approx([3.0, -1.0, 0.4])
    s2 = r14.use_daily(t, days, tier, E.SIZES["sizing"], cost=2.0)
    assert s2.tolist() == pytest.approx([2 * 28 / 10, 0.5 * -11 / 10, 3 / 10])
    # $100,000, whole account per trade: bps a day x 10 = dollars
    assert s.sum() * 10 == pytest.approx(60 - 5 + 4)


def test_judge_flags_a_planted_edge_and_rejects_noise():
    rng = np.random.default_rng(3)
    days = pd.DatetimeIndex([d for d in pd.bdate_range("2016-01-04", "2026-09-30")])
    good = rng.random(len(days)) < 1 / 3
    g = np.where(good, rng.normal(40, 20, len(days)), rng.normal(-5, 20, len(days)))
    t = pd.DataFrame({"day": np.repeat(days, 10), "g": np.repeat(g, 10), "offset": np.tile(range(0, 30, 3), len(days))})
    tier = pd.Series(np.where(good, 2, rng.integers(0, 2, len(days))), days)
    j = r14.judge(t, days, tier, E.SIZES["filter"])
    assert j["pass"] and j["diff"][1] > 0
    noise = pd.Series(rng.integers(0, 3, len(days)), days)
    assert not r14.judge(t, days, noise, E.SIZES["filter"])["checks"]["b"]


def test_holm_and_month_bootstrap():
    adj = r14.holm({"a": 0.001, "b": 0.02, "c": 0.04})
    assert adj["a"][0] == pytest.approx(0.003) and adj["a"][1] and adj["b"][0] == pytest.approx(0.04) and adj["c"][0] == pytest.approx(0.04)
    idx = pd.bdate_range("2016-01-04", periods=400)
    b = r14.month_boot(np.ones(400), idx)
    assert np.allclose(b, 1.0) and len(b) == E.BOOT


def test_ridge_cv_and_score_find_a_planted_input():
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2016-01-04", "2023-12-29")
    d = pd.DataFrame({k: rng.normal(size=len(idx)) for k in E.INPUTS}, idx)
    for k in E.FLAGS:
        d[k] = (rng.random(len(idx)) < 0.2).astype(float)
    d["money"] = 5 * d["vix"] + rng.normal(0, 5, len(idx))
    d["plain"] = (d["gap_rel"] + rng.normal(0, 1, len(idx)) > 0).astype(float)
    d["weekday"] = idx.day_of_week
    _, tests, _ = r14.step_a(d, list(E.INPUTS))
    assert tests["vix"]["survives"] and tests["vix"]["diff"] > 0
    B = r14.step_b(d, list(E.INPUTS), tests)
    assert max(B["coef"], key=lambda k: abs(B["coef"][k])) == "vix"
    assert B["auc"]["2022-23"] > 0.6 and "vix" in B["keep"]
    assert B["scores"]["ridge"].corr(d["money"]) > 0.5


def test_nothing_from_the_holdout_is_read(tmp_path):
    with pytest.raises(RuntimeError):
        r14.inputs(matrix(days=3, start="2026-09-29"))
    raw = "observation_date,VIXCLS\n2026-09-29,18.1\n2026-09-30,.\n2026-10-01,19.0\n"
    s = r14.cut_vix(raw)
    assert s.index.max() <= pd.Timestamp("2026-09-30") and len(s) == 1
    p = tmp_path / "v.csv"
    p.write_text(raw)
    with pytest.raises(RuntimeError):
        r14.load_vix(p)
    snap = pd.DataFrame({"symbol": ["AAA"], "day": [pd.Timestamp("2026-10-01")], "open": [1.0], "p1000": [1.1]})
    with pytest.raises(RuntimeError):
        r14.breadth_at_10(snap, pd.DataFrame({"ticker": ["AAA"], "start": [date(2016, 1, 1)], "end": [date.max]}))
    assert "coed=2026-09-30" in r14.VIX_URL


def test_breadth_counts_members_above_their_open_at_10():
    h = pd.DataFrame({"ticker": ["A", "B", "C", "D", "SPY"], "start": [date(2016, 1, 1)] * 4 + [date(2016, 1, 1)],
                      "end": [date.max, date.max, date.max, date(2016, 1, 5), date.max]})
    days = [pd.Timestamp("2016-01-04"), pd.Timestamp("2016-01-05")]
    snap = pd.DataFrame({"symbol": ["A", "B", "C", "D", "SPY"] * 2, "day": np.repeat(days, 5),
                         "open": [10, 10, 10, 10, 10, 10, 10, 10, 10, 10.0], "p1000": [11, 9, 11, 11, 99, 11, np.nan, 9, 11, 99.0],
                         "close": 50.0})
    b = r14.breadth_at_10(snap, h)
    assert b.loc["2016-01-04", "breadth"] == pytest.approx(3 / 4) and b.loc["2016-01-04", "covered"]
    assert b.loc["2016-01-05", "breadth"] == pytest.approx(1 / 2)  # D left the index, B unpriced, SPY never counts
    assert not b.loc["2016-01-05", "covered"]  # 2 of 3 members priced
    snap2 = snap.copy()
    snap2["close"] = 1.0
    snap2.loc[snap2["day"] == days[1], "p1000"] = 0.0
    assert r14.breadth_at_10(snap2, h).loc["2016-01-04", "breadth"] == b.loc["2016-01-04", "breadth"]
