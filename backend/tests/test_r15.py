import csv
from datetime import date

import numpy as np
import pandas as pd
import pytest

from daytrader.data import quotes as Q
from daytrader.research import exp_r15 as X
from daytrader.research import fills as F
from daytrader.research import r15

SEC = 10**9
T0 = r15.at(date(2024, 6, 11), "10:00")


# --- fills -------------------------------------------------------------------------------------
def test_buying_and_selling_at_once_costs_the_gap():
    assert F.gap_bps(99.99, 100.01) == pytest.approx(2.0)
    buy, sell = F.market_price(True, 99.99, 100.01), F.market_price(False, 99.99, 100.01)
    assert (buy, sell) == (100.01, 99.99)
    assert 10_000 / buy * (buy - sell) == pytest.approx(2.0, abs=0.001)  # $2 on $10,000


def test_trade_profit_long_and_short():
    assert F.trade_bps(1, 100, 101) == pytest.approx(100)
    assert F.trade_bps(-1, 100, 101) == pytest.approx(-100)


@pytest.mark.parametrize("bid,ask,ok", [(10, 10.01, True), (10, 10, True), (10.01, 10, False), (0, 10, False), (10, 0, False), (5, 10, False), (np.nan, np.nan, False)])
def test_unusable_quotes(bid, ask, ok):
    assert bool(F.usable(bid, ask)) is ok


def test_size_units_change_on_2025_11_03():
    assert F.shares_shown(2, date(2025, 10, 31)) == 200
    assert F.shares_shown(200, date(2025, 11, 3)) == 200


# --- quote store -------------------------------------------------------------------------------
class Fake:
    def __init__(self, quotes=(), trades=()):
        self.q, self.t, self.calls = quotes, trades, []

    def __call__(self, path, p):
        self.calls.append((path, p))
        lo, hi = Q.ns(pd.Timestamp(p["start"])), Q.ns(pd.Timestamp(p["end"]))
        if path.endswith("quotes"):
            return {"quotes": [x for x in sorted(self.q, key=lambda x: x["t"], reverse=True) if lo <= Q.ns(pd.Timestamp(x["t"])) <= hi][:1] or None}
        return {"trades": [x for x in self.t if lo <= Q.ns(pd.Timestamp(x["t"])) <= hi]}


def quote(t, bid, ask):
    return {"t": Q.iso(t), "bp": bid, "ap": ask, "bs": 1, "as": 2, "c": ["R"]}


def test_store_uses_the_last_quote_at_or_before_the_time_and_resumes(tmp_path):
    f = Fake([quote(T0 - 5 * SEC, 10, 10.02), quote(T0 + 1000, 11, 11.02)])
    st = Q.QuoteStore(tmp_path / "q.sqlite", f)
    assert st.fetch([("A", T0, None), ("A", T0, None), ("A", T0 - 9 * SEC, "2024-01-02")], threads=1) == 2
    q = st.quotes()
    assert q.loc[("A", T0), "ask"] == 10.02 and np.isnan(q.loc[("A", T0 - 9 * SEC), "bid"])  # "no quote" is saved too
    assert f.calls[1][1]["asof"] == "2024-01-02"
    assert Q.QuoteStore(tmp_path / "q.sqlite", f).fetch([("A", T0, None), ("A", T0 - 9 * SEC, None)]) == 0


def test_store_refuses_the_holdout(tmp_path):
    f = Fake()
    st = Q.QuoteStore(tmp_path / "q.sqlite", f)
    with pytest.raises(ValueError, match="holdout"):
        st.fetch([("A", r15.at(date(2026, 10, 1), "09:31"), None)])
    with pytest.raises(ValueError, match="holdout"):
        st.fetch_stops([("A", r15.at(date(2026, 10, 1), "09:31"), "long", 5.0, None)])
    assert not f.calls


def test_stop_time_is_the_first_trade_at_the_stop(tmp_path):
    tr = [{"t": Q.iso(T0 + k * SEC), "p": p} for k, p in ((3, 10.1), (20, 10.0), (30, 9.9), (61, 9.0))]
    st = Q.QuoteStore(tmp_path / "q.sqlite", Fake(trades=tr))
    st.fetch_stops([("A", T0, "long", 10.0, None), ("A", T0, "short", 10.1, None), ("A", T0, "long", 9.5, None)], threads=1)
    s = st.stops()
    assert s[("A", T0, "long", 10.0)] == T0 + 20 * SEC and s[("A", T0, "short", 10.1)] == T0 + 3 * SEC
    assert s[("A", T0, "long", 9.5)] is None  # the later minute is never looked at


# --- measuring ---------------------------------------------------------------------------------
def trades(**kw):
    r = dict(strategy="orb", symbol="A", day=date(2024, 6, 11), exit_day=date(2024, 6, 11), side=1, entry=100.0, exit=101.0, stop=95.0, target=110.0,
             risk=5.0, slip=2.0, old_net=96.0, entry_t=T0, exit_t=T0 + 600 * SEC, exit_how="market", f_entry=1.0, f_exit=1.0)
    t = pd.DataFrame([r | kw])
    t["gross"] = F.trade_bps(t["side"], t["entry"], t["exit"])
    t["risk_bps"], t["period"] = t["risk"] / t["entry"] * 1e4, "2024-26"
    return t


def book(rows):
    return pd.DataFrame([("A", t, b, a, 1.0, 1.0) for t, b, a in rows], columns=["symbol", "t", "bid", "ask", "bid_size", "ask_size"]).set_index(["symbol", "t"])


def one(t, rows, delay=1):
    return r15.measure(t, book(rows), t["entry_t"], t["exit_t"], delay).iloc[0]


def test_long_buys_the_ask_and_sells_the_bid_one_second_later():
    m = one(trades(), [(T0 + SEC, 99.98, 100.02), (T0 + 601 * SEC, 100.97, 101.03)])
    assert m["net"] == pytest.approx((100.97 / 100.02 - 1) * 1e4)
    assert m["cost"] == pytest.approx(100 - m["net"]) and m["fallback"] == 0
    assert m["too_big"] == (10_000 / 100.02 > 100)


def test_short_sells_the_bid_and_buys_the_ask():
    m = one(trades(side=-1, stop=105.0, target=90.0, exit=99.0), [(T0 + SEC, 99.98, 100.02), (T0 + 601 * SEC, 98.97, 99.03)])
    assert m["net"] == pytest.approx((1 - 99.03 / 99.98) * 1e4)


def test_split_factor_is_applied():
    m = one(trades(f_entry=4.0, f_exit=4.0), [(T0 + SEC, 399.92, 400.08), (T0 + 601 * SEC, 403.88, 404.12)])
    assert m["net"] == pytest.approx((100.97 / 100.02 - 1) * 1e4)


def test_target_exits_cost_nothing():
    m = one(trades(exit=110.0, exit_how="target"), [(T0 + SEC, 99.98, 100.02)])
    assert m["net"] == pytest.approx((110 / 100.02 - 1) * 1e4) and m["fills"] == 1


@pytest.mark.parametrize("bad", [(np.nan, np.nan), (100.1, 100.0), (50.0, 150.0), (400.0, 400.1)])
def test_unusable_or_absurd_quotes_fall_back_to_the_old_price(bad):
    m = one(trades(), [(T0 + SEC, *bad), (T0 + 601 * SEC, 100.97, 101.03)])
    assert m["net"] == pytest.approx((100.97 / 100.02 - 1) * 1e4) and m["fallback"] == 1


def test_entry_beyond_the_stop_is_skipped():
    m = one(trades(stop=99.0), [(T0 + SEC, 98.5, 98.9), (T0 + 601 * SEC, 100.97, 101.03)])
    assert m["skipped"] and np.isnan(m["net"])


def test_missing_download_is_an_error_not_a_guess():
    with pytest.raises(RuntimeError, match="not downloaded"):
        one(trades(), [(T0 + SEC, 99.98, 100.02)])


def test_keys_cover_exactly_what_measuring_needs():
    dip = trades(strategy="dip", entry_t=r15.at(date(2024, 6, 11), "09:30"), exit_day=date(2024, 6, 13), exit_t=r15.at(date(2024, 6, 13), "09:30"))
    t = pd.concat([trades(), dip, trades(exit_how="target")], ignore_index=True)
    t["symbol"] = "QQQ"  # needs no ticker history
    keys = {k[1] for k in r15.quote_keys(t, t["exit_t"].to_numpy())}
    five = 300 * SEC + SEC
    assert keys == {T0, T0 + SEC, T0 + 600 * SEC, T0 + 601 * SEC, *(x + d for x in (dip["entry_t"][0], dip["exit_t"][0]) for d in (0, SEC, five))}


def test_stop_times_replace_the_minute_start():
    t = trades(exit_how="stop", stop=95.0, f_exit=2.0)
    k = ("A", T0 + 600 * SEC, "long", 190.0)
    assert r15.stop_times(t, {k: T0 + 630 * SEC})[0] == T0 + 630 * SEC
    assert r15.stop_times(t, {k: None})[0] == T0 + 600 * SEC


def test_costs_are_counted_once_and_multiples_only_scale_the_cost():
    g, c, d = np.array([10.0, 20.0, 30.0, 40.0]), np.array([4.0, 6.0]), np.arange(4)
    assert r15.net_range(g, d, c, d[:2], 1.0)[0] == pytest.approx(20.0)
    assert r15.net_range(g, d, c, d[:2], 2.0)[0] == pytest.approx(15.0)
    m, lo, hi = r15.net_range(g, d, c, d[:2], 1.0)
    assert m - lo == pytest.approx(hi - m) and lo < m


def test_log_and_report(tmp_path):
    t = pd.concat([trades(day=date(2024, 6, 10 + k), exit=100 + k / 10, old_net=k * 10 - 4.0) for k in range(1, 6)], ignore_index=True)
    meas = {"one second later": t[["strategy", "period", "day", "symbol", "gross", "risk_bps", "entry_t", "exit_how"]].assign(
        net=t["gross"] - 3, cost=3.0, skipped=False, fallback=0, fills=2, gap=2.0, too_big=False)}
    r = r15.retest(t, meas)
    assert r.at[0, "cost"] == pytest.approx(3) and r.at[0, "old_cost"] == pytest.approx(4) and r.at[0, "net2"] == pytest.approx(30 - 6)
    assert r.at[0, "netR1"] == pytest.approx(27 / 500)
    assert r15.write_log(r, tmp_path / "log.csv") == 3
    assert {len(x) for x in csv.reader((tmp_path / "log.csv").open())} == {19}
    m = pd.DataFrame([(d, h, k, w, 3.0) for d, w in ((date(2024, 6, 11), False), (date(2024, 6, 12), True)) for h in X.MAP_TIMES for k in range(-1, 10)],
                     columns=["day", "hhmm", "tenth", "wild", "gap"])
    md = r15.report(m, r)
    assert "| QQQ and SPY | 3.0" in md and "orb: no change" in md


# --- finding trades ----------------------------------------------------------------------------
def test_dips_have_no_cost_in_gross_and_find_the_stop_minute():
    n = 260
    c = 100 + 0.1 * np.arange(n) + 0.3 * (np.arange(n) % 2)
    c[230] = c[229] - 5
    c[231:] = c[230] - 1
    o = np.r_[c[0], c[:-1]]
    lo = np.minimum(o, c) - 0.2
    lo[232] = 80.0  # falls through the stop during session 232
    d = pd.DataFrame({"open": o, "high": np.maximum(o, c) + 0.2, "low": lo, "close": c}, index=pd.bdate_range("2023-01-02", periods=n))
    day = d.index[232]
    mins = pd.date_range(day + pd.Timedelta(hours=9, minutes=30), periods=390, freq="min", tz="America/New_York")
    low = np.full(390, 200.0)
    low[100:] = 80.0
    rows = r15.dip_trades("A", d, lambda x: True, pd.DataFrame({"low": low}, index=mins))
    t = pd.DataFrame(rows, columns=r15.COLS)
    x = t[t["exit_day"] == day.date()].iloc[0]
    assert x["exit_how"] == "stop" and x["exit_t"] == Q.ns(mins[100]) and x["exit"] == pytest.approx(x["stop"])
    assert x["entry"] == pytest.approx(o[231])
    assert x["old_net"] == pytest.approx(F.trade_bps(1, x["entry"] * 1.0005, x["exit"] * 0.9995))


def test_factors_use_repaired_closes_only_for_dips():
    d = pd.Timestamp("2024-06-11")
    t = pd.concat([trades(), trades(strategy="dip")], ignore_index=True)
    out = r15.add_factors(t, pd.Series({d: 400.0}), pd.Series({d: 100.0}), pd.Series({d: 50.0}))
    assert list(out["f_entry"]) == [4.0, 8.0]


def test_sample_is_fixed_and_capped(monkeypatch):
    monkeypatch.setattr(X, "PER_PERIOD", 5)
    t = pd.concat([trades(entry_t=T0 + k * SEC) for k in range(20)], ignore_index=True)
    a, b = r15.mark_sample(t), r15.mark_sample(t.sample(frac=1, random_state=1))
    assert a["sampled"].sum() == 5 and a.equals(b)
