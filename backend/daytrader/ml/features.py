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
}

FEATURES = list(FEATURE_LABELS)

CONTEXT_COLS = ["gap_pct", "prior_day_range_pct", "ret_since_open_pct", "dist_from_high_pct", "dist_from_low_pct"]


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
    for c in CONTEXT_COLS:
        f[c] = float(row[c]) if pd.notna(row[c]) else np.nan
    if market is not None and setup.timestamp in market.index:
        for c, v in market.loc[setup.timestamp].items():
            f[c] = float(v) if pd.notna(v) else np.nan
    return f
