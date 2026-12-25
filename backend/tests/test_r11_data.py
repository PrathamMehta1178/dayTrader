"""R11 daily bars and dividend factor (data/daily.py). Offline: synthetic bars, fake client."""

from __future__ import annotations

from datetime import date
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from daytrader.data import daily


def raw(days, closes, volume=100):
    return [{"t": pd.Timestamp(d, tz=daily.NY).tz_convert("UTC").isoformat(), "o": c, "h": c, "l": c, "c": c, "v": volume}
            for d, c in zip(days, closes)]


class FakeClient:
    """answers[(symbol, adjustment, asof)] -> raw bars; records the requests."""

    def __init__(self, answers):
        self.answers, self.calls = answers, []

    def get_stock_bars(self, req):
        self.calls.append(req)
        return {s: self.answers.get((s, req.adjustment.value, req.asof), []) for s in req.symbol_or_symbols}


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setattr(daily, "r11_path", lambda s, adj: tmp_path / adj / f"{s}.parquet")
    return tmp_path


def fake_dl(answers):
    return SimpleNamespace(client=FakeClient(answers), log=lambda *a: None, requests=0)


def test_end_date_guard(cache):
    dl = fake_dl({})
    with pytest.raises(ValueError, match="holdout"):
        daily._r11_request(dl, ["A"], "all", None, end=date(2026, 10, 1))
    assert dl.client.calls == []  # refused before any request
    with pytest.raises(ValueError, match="holdout"):
        daily.load_daily_r11("A", "all", end=date(2026, 10, 1))
    with pytest.raises(ValueError, match="holdout"):
        daily.dividend_factor(["A"], [date(2026, 9, 30), date(2026, 10, 1)])


def test_returned_holdout_bar_raises():
    with pytest.raises(ValueError, match="holdout"):
        daily._r11_frame(raw(["2026-09-30", "2026-10-01"], [1.0, 1.0]))
    # also when that bar is a zero-volume one that would be dropped
    with pytest.raises(ValueError, match="holdout"):
        daily._r11_frame(raw(["2026-10-01"], [1.0], volume=0))


def test_cached_holdout_bar_raises(cache):
    p = daily.r11_path("A", "all")
    p.parent.mkdir(parents=True)
    idx = pd.DatetimeIndex([pd.Timestamp("2026-10-01", tz=daily.NY)])
    pd.DataFrame({"close": [1.0], "seg": [0]}, index=idx).to_parquet(p)
    with pytest.raises(ValueError, match="holdout"):
        daily.load_daily_r11("A", "all")


def test_padding_bars_dropped():
    f = daily._r11_frame(raw(["2020-01-02"], [5.0]) + raw(["2020-01-03", "2020-01-06"], [5.0, 5.0], volume=0))
    assert list(f.index.date) == [date(2020, 1, 2)]


def test_factor_arithmetic_and_rounding_noise():
    split = np.full((5, 1), 100.0)
    # back-adjusted: 1% dividend on row 2, another 2% on row 4; +-3e-4 noise in between
    all_ = np.array([[97.02], [97.02 * 1.0003], [98.0], [98.0 * 0.9997], [100.0]])
    f = daily.factor_from_closes(all_, split, tol=5e-4)
    assert f[0, 0] == f[1, 0] == 1.0
    assert f[2, 0] == f[3, 0] == pytest.approx(98.0 / (97.02 * 1.0003))
    assert f[4, 0] == pytest.approx(f[3, 0] * 100.0 / (98.0 * 0.9997))
    assert daily.factor_from_closes(all_, split).tolist() == f.tolist()  # default tol = exp_r11.DIV_TOL


def test_factor_missing_bars_and_segments():
    n = np.nan
    all_ = np.array([[n, 50.0], [90.0, 50.0], [n, 50.0], [99.0, 80.0], [99.0, 80.0], [100.0, 80.0]])
    split = np.where(np.isfinite(all_), 100.0, n)
    seg = np.zeros_like(all_)
    seg[3:, 1] = 1
    f = daily.factor_from_closes(all_, split, seg)
    assert np.isfinite(f).all()
    assert (f[:5, 0] == 1).all() and f[5, 0] == pytest.approx(100 / 99)  # gap: ratio 1 on both sides
    assert (f[:, 1] == 1).all()  # another company from row 3: no ratio across the seam


def test_pieces_follow_the_snapshot_asof_rule(monkeypatch):
    from daytrader.research import universe_sp500 as u

    iv = {"GONE": [(date(2010, 1, 1), date(2017, 9, 1))], "NOW": [(date(2010, 1, 1), date.max)]}
    monkeypatch.setattr(u, "membership_intervals", lambda s, h=None: iv[s])
    assert daily.r11_pieces("GONE") == [(date(2016, 12, 31), daily.R11_START, date(2016, 12, 31)),
                                        (date(2017, 8, 31), date(2017, 1, 1), daily.R11_END)]
    now = daily.r11_pieces("NOW")
    assert len(now) == 9 and now[-1] == (daily.R11_END, date(2024, 1, 2), daily.R11_END)
    assert daily.r11_pieces("SPY") == [(None, daily.R11_START, daily.R11_END)]


def test_download_stitches_companies_and_resumes(cache, monkeypatch):
    # OLD: another company from 2018 on (different closes in the overlap). ONE: the same company.
    pieces = {"OLD": [(date(2017, 12, 31), date(2017, 1, 1), date(2017, 12, 31)),
                      (date(2018, 12, 31), date(2018, 1, 1), date(2018, 12, 31))]}
    pieces["ONE"] = pieces["OLD"]
    monkeypatch.setattr(daily, "r11_pieces", lambda s: pieces.get(s, [(None, daily.R11_START, daily.R11_END)]))
    answers = {}
    for adj in ("all", "split"):
        answers |= {("OLD", adj, "2017-12-31"): raw(["2017-12-28", "2017-12-29"], [10, 11]),
                    ("OLD", adj, "2018-12-31"): raw(["2017-12-28", "2017-12-29", "2018-01-02"], [70, 71, 72]),
                    ("ONE", adj, "2017-12-31"): raw(["2017-12-28", "2017-12-29"], [5, 6]),
                    ("ONE", adj, "2018-12-31"): raw(["2017-12-28", "2017-12-29", "2018-01-02"], [5, 6, 7]),
                    ("SPY", adj, None): raw(["2017-12-29"], [200])}
    dl = fake_dl(answers)
    assert daily.download_r11(["SPY", "OLD", "ONE"], dl=dl) == 6
    assert max(pd.Timestamp(c.end) for c in dl.client.calls) < pd.Timestamp("2026-10-01 04:00")  # UTC, naive
    f = daily.load_daily_r11("OLD", "split")
    assert f["close"].tolist() == [10, 11, 72] and f["seg"].tolist() == [0, 0, 1]
    g = daily.load_daily_r11("ONE", "all")
    assert g["close"].tolist() == [5, 6, 7] and (g["seg"] == 0).all()
    n = len(dl.client.calls)
    assert daily.download_r11(["SPY", "OLD", "ONE"], dl=dl) == 0 and len(dl.client.calls) == n
    fac = daily.dividend_factor(["OLD", "ONE"], [date(2017, 12, 28), date(2017, 12, 29), date(2018, 1, 2)])
    assert fac.shape == (3, 2) and (fac == 1).all()
    with pytest.raises(FileNotFoundError):
        daily.dividend_factor(["NOPE"], [date(2017, 8, 31)])
