"""Features for the ML scorer, all known at the moment a setup fires.

Three groups:
- setup:   what the strategy saw (Setup.features: rel volume, VWAP deviation, RSI, ATR%, risk%...)
- context: the stock's day so far (gap, prior-day range, return since open, distance from day high/low)
- market:  SPY at the same minute (return since open, VWAP deviation, RSI)

Every context column is causal (row i uses rows <= i, plus completed prior days), which
`tests/test_features.py` checks the same way the indicator tests do.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..strategies.base import Setup

STRATEGY_CODES = {"orb": 0, "vwap_reversion": 1}

# Human-readable names for the decision trail / SHAP display.
FEATURE_LABELS = {
    "rel_volume": "Relative volume",
    "vwap_dev_pct": "Distance from VWAP (%)",
    "rsi": "RSI",
    "atr_pct": "1-min ATR (% of price)",
    "or_width_pct": "Opening range width (%)",
    "minutes_since_open": "Minutes since open",
    "risk_pct": "Stop distance (% of price)",
    "reward_risk": "Reward:risk",
    "stretch_atr": "Stretch from VWAP (ATRs)",
    "side": "Side (long=1, short=-1)",
    "strategy": "Strategy",
    "gap_pct": "Opening gap (%)",
    "prior_day_range_pct": "Prior day range (%)",
    "ret_since_open_pct": "Stock return since open (%)",
    "dist_from_high_pct": "Distance below day high (%)",
    "dist_from_low_pct": "Distance above day low (%)",
    "mkt_ret_since_open_pct": "SPY return since open (%)",
    "mkt_vwap_dev_pct": "SPY distance from VWAP (%)",
    "mkt_rsi": "SPY RSI",
    "day_of_week": "Day of week",
    # --- regime features (R4, appended; all causal) ---
    "adr_pct": "Average daily range, prior 14 days (%)",
    "range_exhaustion": "Today's range so far / ADR",
    "trend_day_score": "|Return since open| / ADR",
    "trend_alignment": "Return since open / ADR, in trade direction",
    "time_above_vwap": "Share of today's bars closed above VWAP",
    "dist_prior_high_pct": "Distance from prior-day high (%)",
    "dist_prior_low_pct": "Distance from prior-day low (%)",
    "minutes_to_close": "Minutes to close",
    "mkt_realized_vol": "SPY realized vol, last 30 min (daily %)",
    "mkt_range_exhaustion": "SPY range so far / ADR",
}

FEATURES = list(FEATURE_LABELS)

CONTEXT_COLS = ["gap_pct", "prior_day_range_pct", "ret_since_open_pct", "dist_from_high_pct", "dist_from_low_pct"]
REGIME_COLS = [
    "adr_pct", "range_exhaustion", "trend_day_score", "time_above_vwap",
    "dist_prior_high_pct", "dist_prior_low_pct", "minutes_to_close",
]
REGIME_FEATURES = [k for k in FEATURES if k in REGIME_COLS] + ["trend_alignment", "mkt_realized_vol", "mkt_range_exhaustion"]
ADR_DAYS = 14
RVOL_BARS = 30


def add_context_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add causal day-context columns to a prepared (or raw) bar frame, in place."""
    d = df.index.date
    g_open = df["open"].groupby(d).transform("first")
    daily = df.groupby(d).agg(high=("high", "max"), low=("low", "min"), close=("close", "last"))
    prev = daily.shift(1)  # completed prior session only
    prev_close = pd.Series(d, index=df.index).map(prev["close"])
    prev_high = pd.Series(d, index=df.index).map(prev["high"])
    prev_low = pd.Series(d, index=df.index).map(prev["low"])
    run_high = df["high"].groupby(d).cummax()
    run_low = df["low"].groupby(d).cummin()

    df["gap_pct"] = (g_open - prev_close) / prev_close * 100
    df["prior_day_range_pct"] = (prev_high - prev_low) / prev_close * 100
    df["ret_since_open_pct"] = (df["close"] - g_open) / g_open * 100
    df["dist_from_high_pct"] = (run_high - df["close"]) / df["close"] * 100
    df["dist_from_low_pct"] = (df["close"] - run_low) / df["close"] * 100
    add_regime_columns(df, daily=daily, g_open=g_open, run_high=run_high, run_low=run_low,
                       prev_high=prev_high, prev_low=prev_low)
    return df


def add_regime_columns(df: pd.DataFrame, daily=None, g_open=None, run_high=None, run_low=None,
                       prev_high=None, prev_low=None) -> pd.DataFrame:
    """Causal regime columns (trend day vs range day). Uses completed prior sessions for the
    average daily range (ADR) and today's bars up to and including row i."""
    d = df.index.date
    if daily is None:
        daily = df.groupby(d).agg(high=("high", "max"), low=("low", "min"), close=("close", "last"))
        prev = daily.shift(1)
        prev_high = pd.Series(d, index=df.index).map(prev["high"])
        prev_low = pd.Series(d, index=df.index).map(prev["low"])
        g_open = df["open"].groupby(d).transform("first")
        run_high = df["high"].groupby(d).cummax()
        run_low = df["low"].groupby(d).cummin()
    day_range = (daily["high"] - daily["low"]) / daily["close"] * 100
    adr = day_range.rolling(ADR_DAYS, min_periods=5).mean().shift(1)  # prior completed days only
    adr_row = pd.Series(d, index=df.index).map(adr)
    adr_safe = adr_row.where(adr_row > 0)
    range_so_far = (run_high - run_low) / g_open * 100
    ret = (df["close"] - g_open) / g_open * 100
    df["adr_pct"] = adr_row
    df["range_exhaustion"] = range_so_far / adr_safe
    df["trend_day_score"] = ret.abs() / adr_safe
    df["trend_ret_adr"] = ret / adr_safe  # signed; turned into trend_alignment per setup side
    if "vwap" in df:
        above = (df["close"] > df["vwap"]).astype(float)
        df["time_above_vwap"] = above.groupby(d).cumsum() / above.groupby(d).cumcount().add(1)
    else:
        df["time_above_vwap"] = np.nan
    df["dist_prior_high_pct"] = (df["close"] - prev_high) / df["close"] * 100
    df["dist_prior_low_pct"] = (df["close"] - prev_low) / df["close"] * 100
    if "minutes_to_close" not in df:
        df["minutes_to_close"] = np.nan
    # realized volatility of 1-min log returns over the last RVOL_BARS bars of today, scaled to a day
    lr = np.log(df["close"]).groupby(d).diff()
    rv = lr.groupby(d).rolling(RVOL_BARS, min_periods=10).std().reset_index(level=0, drop=True)
    df["realized_vol"] = rv.reindex(df.index) * np.sqrt(390) * 100
    return df


def market_frame(spy_prepared: pd.DataFrame) -> pd.DataFrame:
    """SPY columns used as market context, indexed by timestamp."""
    m = spy_prepared.copy()
    add_context_columns(m)
    return pd.DataFrame(
        {
            "mkt_ret_since_open_pct": m["ret_since_open_pct"],
            "mkt_vwap_dev_pct": m["vwap_dev_pct"],
            "mkt_rsi": m["rsi"],
            "mkt_realized_vol": m["realized_vol"],
            "mkt_range_exhaustion": m["range_exhaustion"],
        }
    )


def setup_features(setup: Setup, df: pd.DataFrame, market: pd.DataFrame | None = None) -> dict[str, float]:
    """Feature vector for one setup. `df` must already have context columns
    (add_context_columns) and contain the setup's timestamp."""
    f: dict[str, float] = {k: np.nan for k in FEATURES}
    f.update({k: float(v) for k, v in setup.features.items() if k in f})
    f["reward_risk"] = float(setup.reward_risk)
    f["side"] = 1.0 if setup.side == "long" else -1.0
    f["strategy"] = float(STRATEGY_CODES.get(setup.strategy, -1))
    f["day_of_week"] = float(setup.timestamp.day_of_week)
    row = df.loc[setup.timestamp]
    for c in CONTEXT_COLS + REGIME_COLS:
        if c in row.index:
            f[c] = float(row[c]) if pd.notna(row[c]) else np.nan
    if "trend_ret_adr" in row.index and pd.notna(row["trend_ret_adr"]):
        f["trend_alignment"] = f["side"] * float(row["trend_ret_adr"])
    if market is not None and setup.timestamp in market.index:
        for c, v in market.loc[setup.timestamp].items():
            f[c] = float(v) if pd.notna(v) else np.nan
    return f
