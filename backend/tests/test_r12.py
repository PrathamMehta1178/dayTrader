import numpy as np
import pandas as pd
import pytest

from daytrader.research import r12


def index_bars(days=40, seed=0, start="2024-01-02", trend_day=None):
    """Quiet random days; `trend_day` rises steadily from the open."""
    rng = np.random.default_rng(seed)
    out, px = [], 100.0
    for k, d in enumerate(pd.bdate_range(start, periods=days)):
        steps = rng.normal(0, 0.0001, r12.M)
        if k == trend_day:
            steps = steps + 0.00008
        c = px * np.exp(np.cumsum(steps))
        o = np.r_[px, c[:-1]]
        ix = pd.date_range(f"{d.date()} 09:30", periods=r12.M, freq="min", tz="America/New_York")
        out.append(pd.DataFrame({"open": o, "high": np.maximum(o, c), "low": np.minimum(o, c), "close": c, "volume": 1000.0}, index=ix))
        px = c[-1]
    return pd.concat(out)


def test_trend_day_is_bought_held_and_closed_at_the_close():
    a = r12.to_matrix(index_bars(trend_day=30))
    t = r12.noise_trades(a)
    t = t[t["day"] == a["days"][30]]
    assert (t["side"] == 1).all() and t["g"].sum() > 100
    last = t.iloc[-1]
    assert last["xm"] == r12.M and last["xp"] == a["close"][30, -1]
    assert last["ep"] == a["open"][30, last["em"]]  # filled at the open after the decision


def test_noise_trades_never_use_later_data():
    """Scramble everything after 12:00 on day 30: trades decided before then must not change."""
    a = r12.to_matrix(index_bars(trend_day=30))
    b = {k: v.copy() for k, v in a.items()}
    for c in ("open", "high", "low", "close"):
        b[c][30, 151:] *= 1.5
        b[c][31:] *= 0.7
    ta, tb = r12.noise_trades(a), r12.noise_trades(b)

    def early(t):
        return t[(t["day"] < a["days"][30]) | ((t["day"] == a["days"][30]) & (t["em"] <= 150))][["day", "side", "em", "ep", "move"]].reset_index(drop=True)

    assert len(early(ta)) > 0
    pd.testing.assert_frame_equal(early(ta), early(tb))


def test_later_fill_uses_a_later_price():
    a = r12.to_matrix(index_bars(trend_day=30))
    t0, t5 = r12.noise_trades(a), r12.noise_trades(a, delay=5)
    assert t5.iloc[0]["em"] == t0.iloc[0]["em"] + 5
    assert t5["g"].sum() < t0["g"].sum()  # late into a trend earns less


def test_index_data_refuses_the_holdout():
    with pytest.raises(RuntimeError):
        r12.to_matrix(index_bars(days=3, start="2026-09-29"))


def fake_panel(edge=0.0, seed=0):
    rng = np.random.default_rng(seed)
    days = pd.DatetimeIndex([*pd.bdate_range("2016-01-04", periods=400), *pd.bdate_range("2022-01-03", periods=200), *pd.bdate_range("2024-01-02", periods=200)])
    d = pd.DataFrame({f: rng.normal(size=len(days) * 50).astype("float32") for f in r12.FEATURES})
    d["day"], d["symbol"] = np.repeat(days, 50), "T"
    d["earn"], d["cost"], d["adr"] = 0.0, 4.0, np.float32(0.02) + d["adr"] * np.float32(0.001)
    d["y"] = rng.normal(0, 100, len(d)) + np.where(d["gap"] > d["gap"].quantile(0.9), edge, 0)
    return d


def test_filter_search_finds_a_planted_edge_and_rejects_noise():
    _, noise = r12.filter_pairs(fake_panel(0), min_n=100)
    best, real = r12.filter_pairs(fake_panel(150), min_n=100)
    assert noise["means"]["2016-21"] > 5  # the winners of a search on noise look good where they were picked
    assert noise["means"]["2022-23"] < noise["means"]["2016-21"] / 2
    assert best.iloc[0]["rule"].startswith("long: gap top")
    assert real["means"]["2022-23"] > 50 and real["means"]["2024-26"] > 50


def test_filter_search_needs_many_different_days():
    d = fake_panel(0)
    d["m_day"] = np.where(d["day"].isin(d["day"].unique()[:9]), 99.0, 0.0)  # extreme on nine days only (over 2% of 2016-21)
    few, _ = r12.filter_pairs(d, min_n=1, min_days=5, top=10_000)
    many, _ = r12.filter_pairs(d, min_n=1, min_days=30, top=10_000)
    nine_days = few[(few["rule"].str.contains("m_day top 2%"))]
    assert len(nine_days) > 0 and len(many) < len(few)
    assert not many["rule"].isin(nine_days["rule"]).any()


def test_bootstrap_resamples_days_not_trades():
    day = np.repeat(np.arange(20), 100)
    v = np.repeat(np.random.default_rng(0).normal(size=20), 100)
    lo, hi = r12.boot(v, day)
    assert hi - lo > 0.5  # 2,000 copies of 20 results carry only 20 results' worth of certainty
