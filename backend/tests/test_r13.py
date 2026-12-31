import numpy as np
import pandas as pd
import pytest

from daytrader.research import exp_r13 as X
from daytrader.research import r13

N = 260
DAYS = pd.bdate_range("2017-01-02", periods=N)


def stock(path, start=0, spread=0.0):
    """Daily bars whose open equals the previous close."""
    c = np.asarray(path, float)
    o = np.r_[c[0], c[:-1]]
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) + spread, "low": np.minimum(o, c) - spread, "close": c, "seg": 0},
                        index=DAYS[start:start + len(c)])


def rising(n, noise=0.3):
    """A steady uptrend with small wiggles, so ATR and RSI exist."""
    return 100 + 0.1 * np.arange(n) + noise * (np.arange(n) % 2)


def dip(after, n=205):
    """Uptrend, a sharp drop at session 204 (the dip signal), then `after`."""
    base = rising(n)
    base[204] = base[203] - 5
    return np.r_[base, after]


def panel(**paths):
    return r13.build_panel({k: stock(v, spread=0.2) for k, v in paths.items()}, DAYS, lambda s, d: np.ones(len(d), bool))


def run(path, exit_, cost=0.0, **kw):
    P = panel(A=path)
    eq, t, stuck = r13.simulate(P, "dip", exit_, cost, slots=1, **kw)
    return P, eq, t, stuck


LOW = dip([])[-1]


def test_a_loser_that_recovers_is_sold_at_break_even_or_better():
    after = np.r_[np.full(30, LOW - 4), np.full(25, LOW + 2)]  # drops after the buy, back above the price 30 days later
    _, eq, t, stuck = run(dip(after), "never")
    assert len(t) == 1 and t.at[0, "why"] == "signal"
    assert t.at[0, "buy"] == 205 and t.at[0, "paid"] == pytest.approx(LOW)
    assert t.at[0, "sell"] == 205 + 31 and t.at[0, "got"] == pytest.approx(LOW + 2)
    assert eq[-1] == pytest.approx(10_000 * (LOW + 2) / LOW)
    assert eq[210] == pytest.approx(10_000 * (LOW - 4) / LOW) and stuck[220] == 1.0  # the open loss shows in the account


def test_the_stop_and_the_plain_exit_take_the_loss():
    after = np.full(55, LOW - 4)
    P, eq, t, _ = run(dip(after), "nostop")
    assert t["ret"].iloc[0] == pytest.approx(-4 / LOW)
    P, eq, t, _ = run(dip(np.r_[LOW - 0.5, np.full(54, LOW - 30)]), "normal")
    stop = LOW - 2.5 * P.ind["atr14"][204, 0]
    assert t.at[0, "why"] == "stop" and t.at[0, "got"] == pytest.approx(stop)


def test_a_loser_that_never_recovers_is_marked_at_its_price():
    _, eq, t, _ = run(dip(np.full(55, LOW / 2)), "never")
    assert t.at[0, "why"] == "still held" and t.at[0, "ret"] == pytest.approx(-0.5)
    assert eq[-1] == pytest.approx(5_000)


def test_merger_pays_the_last_price_and_failure_pays_nothing(monkeypatch):
    path = dip(np.full(10, LOW - 4))
    _, eq, t, _ = run(path, "never")
    assert t.at[0, "why"] == "merged" and eq[-1] == pytest.approx(10_000 * (LOW - 4) / LOW)
    monkeypatch.setattr(X, "FAILED", frozenset({("A", str(DAYS[len(path) - 1].date()))}))
    _, eq, t, _ = run(path, "never")
    assert t.at[0, "why"] == "failed" and eq[-1] == 0


def test_give_up_sells_after_the_limit(monkeypatch):
    monkeypatch.setattr(X, "GIVE_UP", 20)
    _, _, t, _ = run(dip(np.full(55, LOW - 4)), "giveup")
    assert t.at[0, "why"] == "gave up" and t.at[0, "sell"] - t.at[0, "buy"] == 20


def test_costs_are_paid_on_both_sides_and_never_means_never():
    _, eq, t, _ = run(dip(np.r_[np.full(30, LOW - 4), np.full(25, LOW + 0.05)]), "never", cost=0.001)
    assert t.at[0, "why"] == "still held"  # up 5 cents is still a loss after costs
    _, eq, t, _ = run(dip(np.full(55, LOW + 3)), "nostop", cost=0.001)
    assert eq[-1] == pytest.approx(10_000 * t.at[0, "got"] / (LOW * 1.001))


def market(k=40, seed=0):
    rng = np.random.default_rng(seed)
    return {f"S{i}": 50 * np.exp(np.cumsum(rng.normal(0.0005, 0.02, N))) for i in range(k)}


@pytest.mark.parametrize("entry", X.ENTRIES)
@pytest.mark.parametrize("exit_", X.EXITS)
def test_account_adds_up_and_never_borrows(entry, exit_):
    P = panel(**market())
    eq, t, _ = r13.simulate(P, entry, exit_)
    assert eq[-1] == pytest.approx(X.CASH + (t["size"] * t["ret"]).sum())  # profit is exactly the sum of the trades
    for d in range(X.FIRST, N):
        live = t[(t["buy"] <= d) & (t["sell"] > d)]
        assert len(live) <= X.SLOTS
        spent = t.loc[t["buy"] <= d, "size"].sum() - (t["size"] * (1 + t["ret"]))[(t["sell"] <= d) & (t["why"] != "still held")].sum()
        assert spent <= X.CASH + 1e-6
    if exit_ == "never":
        assert (t.loc[t["why"] == "signal", "ret"] >= 0).all()


@pytest.mark.parametrize("entry", X.ENTRIES)
def test_no_peeking(entry):
    a = market()
    b = {k: np.r_[v[:230], v[230:] * np.linspace(1.5, 3, N - 230)] for k, v in a.items()}
    ea, ta, _ = r13.simulate(panel(**a), entry, "never")
    eb, tb, _ = r13.simulate(panel(**b), entry, "never")
    np.testing.assert_allclose(ea[:230], eb[:230])
    cols = ["name", "buy", "paid"]
    pd.testing.assert_frame_equal(ta.loc[ta["buy"] <= 230, cols].sort_values(cols).reset_index(drop=True), tb.loc[tb["buy"] <= 230, cols].sort_values(cols).reset_index(drop=True))


def test_a_reused_ticker_becomes_two_companies_and_spin_offs_are_repaired():
    old, new = stock(np.full(100, 50.0)), stock(np.full(120, 900.0), start=130)
    P = r13.build_panel({"A": pd.concat([old, new])}, DAYS, lambda s, d: np.ones(len(d), bool))
    assert len(P.names) == 2 and list(P.ended) == [1, 0]
    df = stock(np.r_[np.full(10, 90.0), np.full(10, 9.0)])
    df.iloc[10, 0] = 9.0
    df.index = pd.bdate_range("2017-11-15", periods=20)
    assert df.index[10] == pd.Timestamp("2017-11-29")
    np.testing.assert_allclose(r13.repair(df, "CNX")["close"], 9.0)


def test_switch_matches_the_fund_and_sits_out():
    c = np.linspace(100, 150, N)
    o = np.r_[c[0], c[:-1]]
    eq = r13.switch(o, c, np.ones(N, bool), 0.0)
    assert eq[-1] == pytest.approx(c[-1] / o[X.FIRST])
    assert r13.switch(o, c, np.zeros(N, bool), 0.0)[-1] == 1.0


def minutes(levels):
    """QQQ-like minute data: each session is flat except the paths given in `levels` {session: 390 closes}."""
    n = 230
    c = np.full((n, 390), 100.0)
    for d, v in levels.items():
        c[d] = v
    o = np.c_[c[:, :1], c[:, :-1]]
    days = pd.bdate_range("2017-01-02", periods=n).to_numpy()
    raw = {"open": o, "high": np.maximum(o, c), "low": np.minimum(o, c), "close": c, "volume": np.ones_like(c), "n": np.full(n, 390), "days": days}
    return r13.adjust_minutes(raw, pd.Series(c[:, -1], pd.DatetimeIndex(days)))


def test_a_losing_momentum_long_is_carried_until_break_even(monkeypatch):
    fall = np.r_[np.full(29, 100.0), np.full(31, 103.0), np.full(330, 99.0)]
    flat, back = np.full(390, 99.0), np.r_[np.full(200, 99.0), np.full(190, 104.0)]
    q = minutes({210: fall, 211: flat, 212: flat, 213: back, **{d: np.full(390, 104.0) for d in range(214, 230)}})
    t0 = pd.DataFrame({"day": [q["days"][210]], "side": [1], "em": [30], "ep": [103.0], "move": [0.03], "xp": [99.0], "xm": [61]})
    monkeypatch.setattr(r13, "noise_trades", lambda *a, **k: t0)
    eq, t = r13.momentum(q, "nostop", 0, cost=0.0)
    assert eq[-1] == pytest.approx(99 / 103)
    eq, t = r13.momentum(q, "never", 0, cost=0.0)
    assert t.at[0, "why"] == "recovered" and t.at[0, "sell"] == 213 and eq[-1] == pytest.approx(1.0)
    assert eq[211] == pytest.approx(99 / 103)  # the open loss shows while it is held


def test_lead_interval_needs_a_real_lead():
    days = pd.bdate_range("2022-01-03", periods=1200)
    rng = np.random.default_rng(0)
    b = rng.normal(0, 0.01, 1200)
    noise = rng.normal(0, 0.005, 1200)
    assert r13.lead_ci(b + noise + 0.002, b, days)[1] > 0
    lo, hi = r13.lead_ci(b + noise - noise.mean(), b, days)[1:]
    assert lo < 0 < hi
