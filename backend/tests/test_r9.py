"""R9 (stocks in play): news / filing causality, scanner causality, earnings flags, split-safe gaps."""

from __future__ import annotations

from datetime import time

import numpy as np
import pandas as pd
import pytest

from daytrader.data import edgar, news
from daytrader.research import inplay, r9

NY = "America/New_York"


def ts(s: str) -> pd.Timestamp:
    return pd.Timestamp(s, tz=NY)


# ---------------------------------------------------------------------------------------------
# News causality
# ---------------------------------------------------------------------------------------------
def _headlines(rows):
    return news.to_frame(
        [{"id": i, "created_at": c, "updated_at": u, "headline": h, "symbols": ["AAA"], "source": "x",
          "content": "BODY", "summary": "SUMMARY"} for i, (c, u, h) in enumerate(rows)]
    )


def test_to_frame_keeps_metadata_only():
    df = _headlines([("2026-05-01T13:00:00Z", "2026-05-01T13:00:00Z", "A")])
    assert list(df.columns) == news.COLUMNS
    assert "content" not in df and "summary" not in df


def test_news_counts_strictly_before_decision():
    t = ts("2026-05-04 09:35")
    df = _headlines([
        (t.tz_convert("UTC").isoformat(), t.tz_convert("UTC").isoformat(), "at t"),
        ((t - pd.Timedelta(seconds=1)).tz_convert("UTC").isoformat(), t.tz_convert("UTC").isoformat(), "1s before"),
        ((t + pd.Timedelta(minutes=5)).tz_convert("UTC").isoformat(), t.tz_convert("UTC").isoformat(), "after"),
        ((t - pd.Timedelta(hours=19)).tz_convert("UTC").isoformat(), t.tz_convert("UTC").isoformat(), "too old"),
    ])
    known = news.news_before(df, t, pd.Timedelta(hours=18))
    assert list(known["headline"]) == ["1s before"]
    assert int(news.count_before(df["created_at"], t, pd.Timedelta(hours=18))[0]) == 1


def test_news_uses_created_at_not_updated_at():
    t = ts("2026-05-04 09:35")
    # created after the decision but (impossibly) "updated" before it, and created before / updated after
    df = _headlines([
        ("2026-05-04T13:40:00Z", "2026-05-04T12:00:00Z", "created after"),
        ("2026-05-04T13:00:00Z", "2026-05-04T15:00:00Z", "created before, edited after"),
    ])
    known = news.news_before(df, t)
    assert list(known["headline"]) == ["created before, edited after"]


def test_fetch_range_never_requests_the_holdout():
    class FakeSession:
        def __init__(self):
            self.calls = []

        def get(self, params):
            self.calls.append(params)
            return {"news": [], "next_page_token": None}

    s = FakeSession()
    news.fetch_range("AAA", ts("2026-09-01"), ts("2026-12-31"), s)
    assert pd.Timestamp(s.calls[0]["end"]) < news.NEWS_END_EXCLUSIVE
    s2 = FakeSession()
    assert news.fetch_range("AAA", ts("2026-10-02"), ts("2026-12-31"), s2).empty and not s2.calls


def test_catalyst_windows_are_causal():
    sessions = pd.DatetimeIndex([ts("2024-02-05"), ts("2024-02-06")])  # Mon, Tue
    prev = pd.Series([ts("2024-02-02"), ts("2024-02-05")])  # Fri, Mon
    asof = time(9, 35)
    ev = pd.Series([
        ts("2024-02-02 16:01"), ts("2024-02-02 15:59"),  # Fri after / before the close: earnings window for Mon
        ts("2024-02-06 09:35"), ts("2024-02-06 09:34:59"),  # exactly at Tue's decision / just before
    ])
    n, e = inplay.catalyst_counts(sessions, prev, asof, ev, ev)
    # news (18 h): Mon 09:35 looks back to Sun 15:35 -> none; Tue: only the 09:34:59 event
    assert list(n) == [0, 1]
    # earnings (since prior 16:00 close): Mon gets Fri 16:01 only; Tue gets 09:34:59 only
    assert list(e) == [1, 1]


# ---------------------------------------------------------------------------------------------
# Earnings-headline rule
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("h", [
    "Apple Q3 Earnings Beat Estimates",
    "JPMorgan Reports Second-Quarter 2026 Results",
    "Nike Reports Q4 Revenue Decline of 8%",
    "Tesla Reports Mixed Q1 2026 Results",
    "Snowflake Reports Earnings Beat and Raises Revenue Forecast",
    "Microsoft Raises Full-Year Guidance",
    "Tesla EPS Misses Consensus",
    "Delta Reports Record Quarter Revenue",
    "Coca-Cola reaffirms 2026 outlook",
])
def test_earnings_flag_positives(h):
    assert news.is_earnings_headline(h)


@pytest.mark.parametrize("h", [
    "Apple to Report Q3 Results on July 30",
    "Nvidia Earnings Preview: What to Expect",
    "Pfizer Wins FDA Approval for New Drug",
    "Amazon Will Host Q2 Conference Call",
    "Boeing Names New CFO",
    "FDA guidance on biosimilars",
    "Microsoft Announces Fiscal Year 2026 Fourth-Quarter Earnings Release Date",
    "Multiple Analysts Adjust Price Targets on Lululemon Following Q1 Earnings",
    "Goldman Sachs Lowers Year-End Gold Price Forecast to $4,900",
    "Bank of America Revises Nike Fiscal Year 2026 EPS Estimate",
    "Glenview Capital Rebalances CVS Health Position Following Strong Q1 Results",
    "Eli Lilly Announces Positive Phase 3 Results for Retatrutide",
    "Gilead Sciences to Release First Quarter 2026 Financial Results on May 7, 2026",
    "JPMorgan Chase Updates Precious Metals Market Outlook",
    "",
])
def test_earnings_flag_negatives(h):
    assert not news.is_earnings_headline(h)


def test_edgar_item_202_and_holdout_drop():
    cols = {
        "accessionNumber": ["a", "b", "c", "d"],
        "form": ["8-K", "8-K", "8-K/A", "8-K"],
        "filingDate": ["2024-02-01", "2024-03-01", "2024-02-02", "2026-10-15"],
        "acceptanceDateTime": ["2024-02-01T21:30:30.000Z", "2024-03-01T12:00:00.000Z", "2024-02-02T12:00:00.000Z", "2026-10-15T12:00:00.000Z"],
        "items": ["2.02,9.01", "5.02", "2.02", "2.02"],
    }
    df = edgar.parse_filings(cols)
    assert list(df["accession"]) == ["a", "b"]  # amendment and holdout row dropped
    assert list(df["is_earnings"]) == [True, False]
    assert str(df["accepted_at"].dt.tz) == "UTC"
    assert df["accepted_at"].iat[0].tz_convert(NY).hour == 16  # 21:30Z = 16:30 ET (Apple's release time)


# ---------------------------------------------------------------------------------------------
# Scanner causality and split-safe gaps
# ---------------------------------------------------------------------------------------------
def _minutes(days, vol_first5=100.0, vol_rest=10.0):
    frames = []
    for d in days:
        idx = pd.date_range(f"{d} 09:30", periods=390, freq="1min", tz=NY)
        v = np.full(390, vol_rest)
        v[:5] = vol_first5
        frames.append(pd.DataFrame({"open": 100.0, "high": 100.5, "low": 99.5, "close": 100.0, "volume": v}, index=idx))
    return pd.concat(frames)


def test_first_window_uses_only_bars_before_935():
    bars = _minutes(["2024-03-01"])
    v = inplay.first_window_volume(bars, time(9, 35))
    assert v.iat[0] == 500.0
    bars2 = bars.copy()
    bars2.loc[bars2.index.time >= time(9, 35), "volume"] *= 1000  # the 09:35 bar and later change
    assert inplay.first_window_volume(bars2, time(9, 35)).iat[0] == 500.0


def test_relvol_uses_prior_days_only():
    days = pd.bdate_range("2024-01-02", periods=30).strftime("%Y-%m-%d")
    v = inplay.first_window_volume(_minutes(days), time(9, 35))
    rv = inplay.relative_volume(v)
    v2 = v.copy()
    v2.iloc[-1] *= 10  # today's volume changes today's relvol, never the earlier ones
    rv2 = inplay.relative_volume(v2)
    pd.testing.assert_series_equal(rv.iloc[:-1], rv2.iloc[:-1])
    assert rv2.iloc[-1] == pytest.approx(10.0)
    assert rv.iloc[:9].isna().all()  # fewer than 10 prior sessions: no baseline


def _daily(prices, start="2024-06-03"):
    idx = pd.bdate_range(start, periods=len(prices), tz=NY)
    o = np.array([p[0] for p in prices], float)
    c = np.array([p[1] for p in prices], float)
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.01, "low": np.minimum(o, c) * 0.99, "close": c, "volume": 1e6}, index=idx)


def test_gap_is_split_safe_on_adjusted_bars():
    # A 10:1 split between day 5 and day 6. Split-adjusted bars (what Alpaca returns with
    # adjustment=split) show no jump; the real move that day is +3%.
    adj = _daily([(100, 100)] * 5 + [(103, 104)] + [(104, 104)] * 3)
    f = inplay.daily_features(adj)
    assert f["gap_pct"].iat[5] == pytest.approx(3.0)
    assert inplay.daily_features(adj)["gap_pct"].abs().max() < 5
    # the raw series would show -90%: the scanner must be fed adjusted bars
    from daytrader.data import daily, historical

    assert daily.ADJUSTMENT == "split" and historical.ADJUSTMENT == "split"


def test_scan_symbol_score_is_causal():
    days = pd.bdate_range("2024-01-02", periods=40)
    d = _daily([(100, 100)] * 39 + [(104, 105)], start="2024-01-02")
    bars = _minutes(days.strftime("%Y-%m-%d"))
    s1 = inplay.scan_symbol("AAA", d, inplay.first_window_volume(bars), None, None)
    bars2 = bars.copy()
    bars2.loc[bars2.index.time >= time(9, 35), "volume"] *= 50
    s2 = inplay.scan_symbol("AAA", d, inplay.first_window_volume(bars2), None, None)
    pd.testing.assert_series_equal(s1["score"], s2["score"])
    last = s1.iloc[-1]
    assert last["gap_pct"] == pytest.approx(4.0)
    assert np.isfinite(last["score"])


# ---------------------------------------------------------------------------------------------
# Daily simulations
# ---------------------------------------------------------------------------------------------
def test_sim_open_to_close_stop_and_close():
    fill, px, kind = r9.sim_open_to_close("long", 100, 101, 98.9, 100.5, 1.0, 0.0)
    assert (fill, px, kind) == (100, 99.0, "stop")
    fill, px, kind = r9.sim_open_to_close("short", 100, 100.5, 97, 98, 1.0, 0.0)
    assert (px, kind) == (98, "close")


def test_sim_hold_gap_through_stop_exits_at_open():
    o = np.array([100, 101, 95, 96.0])
    h = np.array([101, 102, 96, 97.0])
    lo = np.array([99, 100, 94, 95.0])
    c = np.array([100, 101, 95, 96.0])
    fill, px, j, kind = r9.sim_hold("long", 0, "close", 3, 3.0, o, h, lo, c, 0.0)
    assert (fill, px, j, kind) == (100, 95, 2, "open")
    fill, px, j, kind = r9.sim_hold("long", 1, "open", 1, 5.0, o, h, lo, c, 0.0)
    assert (fill, px, j, kind) == (101, 101, 1, "close")


def test_first_k_per_day():
    t0 = ts("2024-03-01 10:00")
    df = pd.DataFrame({
        "timestamp": [t0, t0, t0, t0 + pd.Timedelta(minutes=1), t0 + pd.Timedelta(days=1)],
        "symbol": ["A", "B", "C", "D", "A"], "score": [1.0, 2.0, np.nan, 9.0, 1.0], "net_r": [0.1, 0.2, 0.5, 0.3, 0.4],
    })
    df["day"] = df["timestamp"].dt.normalize()
    out = r9.first_k_per_day(df, 2)
    # same minute: higher score first (C has no score: last), later D is over budget
    assert list(zip(out["day"].dt.day, out["symbol"])) == [(1, "A"), (1, "B"), (2, "A")]
    df.loc[1, "net_r"] = np.nan  # an unfillable setup does not use up the budget
    assert set(r9.first_k_per_day(df, 2).query("day.dt.day == 1")["symbol"]) == {"A", "C"}


def test_selection_rule_needs_min_trades():
    from daytrader.research import exp_r9

    res = {"a": {"trades": 299, "net_bps": {"avg": 50.0}}, "b": {"trades": 300, "net_bps": {"avg": -1.0}},
           "c": {"trades": 900, "net_bps": {"avg": 2.0}}}
    assert exp_r9.select(res, ["a", "b", "c"]) == "c"
    assert exp_r9.select({"a": res["a"]}, ["a"]) is None
