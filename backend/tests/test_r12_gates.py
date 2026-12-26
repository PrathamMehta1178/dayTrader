import numpy as np
import pandas as pd
import pytest

from daytrader.research import r12, r12_gates as G
from tests.test_r12 import index_bars


def test_features_never_use_later_data():
    """Scramble everything after 12:00 on day 50: the features of signals decided before then must not change."""
    a = r12.to_matrix(index_bars(days=60, trend_day=50))
    b = {k: v.copy() for k, v in a.items()}
    for c in ("open", "high", "low", "close", "volume"):
        b[c][50, 151:] *= 1.5
        b[c][51:] *= 0.7
    x, y = (G.signals("QQQ", m, m) for m in (a, b))
    cols = ["day", "offset", "side", "em", "price", "typical", *[f"x_{f}" for f in G.FEATURES]]

    def early(t):
        return t[(t["day"] < a["days"][50]) | ((t["day"] == a["days"][50]) & (t["em"] <= 150))][cols].reset_index(drop=True)

    assert (early(x)["day"] == a["days"][50]).any()
    pd.testing.assert_frame_equal(early(x), early(y))


def fake_signals(edge, seed=0, funds=("QQQ",)):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2016-02-01", "2023-12-29")
    out = []
    for s in funds:
        d = pd.DataFrame({f"x_{f}": rng.normal(size=len(days) * 4) for f in G.FEATURES})
        d["day"], d["symbol"], d["strategy"] = np.repeat(days, 4), s, "noise"
        d["net_r"] = rng.normal(0, 0.5, len(d)) + edge * np.sign(d["x_move"])
        d["net"] = d["net_r"] * 77
        out.append(d)
    return pd.concat(out, ignore_index=True)


@pytest.mark.parametrize("target", ["net_cls_iso", "net_reg", "linear"])
def test_model_gate_finds_a_planted_edge(target):
    q = G.model_gate(fake_signals(0.2), target, ["QQQ"], last=2023)
    assert q["day"].dt.year.min() == G.FIRST_GATED
    assert q["net_r"][q["ok"]].mean() > q["net_r"].mean() + 0.1


def test_model_gate_ignores_the_year_it_scores_and_later():
    a = fake_signals(0.2)
    b = a.copy()
    late = b["day"] >= "2021-01-01"
    b.loc[late, "net_r"] *= -5
    qa, qb = (G.model_gate(x, "linear", ["QQQ"], last=2021) for x in (a, b))
    pd.testing.assert_series_equal(qa["score"], qb["score"])
    pd.testing.assert_series_equal(qa["threshold"], qb["threshold"])


def trades(rows):
    t = pd.DataFrame(rows, columns=["side", "em", "g", "ok"])
    return t.assign(day=pd.Timestamp("2024-01-03"), price=100.0, ep=100.0, typical=0.01, offset=0, net=t["g"] - 1)


def test_gates_run_in_order_with_the_real_risk_rules():
    s = G.simulate(trades([(1, 30, 101.0, True), (1, 90, 50.0, True), (-1, 380, 50.0, True)]))
    assert list(s["status"]) == ["taken", "repeat", "risk"]  # 15:50 is inside the no-entry window
    assert s["shares"].iloc[0] == 250  # 25% position cap binds, not the 0.5% risk budget (500 shares)
    assert s["pnl"].iloc[0] == pytest.approx(250.0)  # 100 bps net on $25,000


def test_a_signal_the_model_rejects_uses_up_that_side_for_the_day():
    s = G.simulate(trades([(1, 30, 101.0, False), (1, 90, 101.0, True), (-1, 120, 101.0, True)]))
    assert list(s["status"]) == ["model", "repeat", "taken"]


def test_budget_and_daily_loss_limit():
    s = G.simulate(trades([(1, 30 * k, 11.0, True) for k in range(1, 6)]), once=False)
    assert list(s["status"]) == ["taken"] * 3 + ["budget"] * 2
    s = G.simulate(trades([(1, 30, -900.0, True), (-1, 60, 11.0, True)]))  # 9% against 25% of the account is over the 2% limit
    assert list(s["status"]) == ["taken", "risk"]
