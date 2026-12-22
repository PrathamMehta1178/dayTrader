"""R3 (#44): complementary trend strategies: trend pullback on in-play stocks, gap plays.

Hypotheses are written here (and in the PR body) BEFORE each experiment is run. Fast iteration on
every third symbol of the research universe (36 names), 2024-01-02 onward, 1 baseline draw; the
best 1-2 variants are confirmed on the full universe with 3 draws.
"""

from __future__ import annotations

from datetime import date

from ..strategies.gap import GapParams, GapPlay
from ..strategies.trend_pullback import TrendPullback, TrendPullbackParams
from .experiments import Experiment, register
from .universe import UNIVERSE_FILE, load_universe


def _fast_symbols() -> list[str] | None:
    return load_universe()[::3] if UNIVERSE_FILE.exists() else None


FAST = dict(symbols=_fast_symbols(), start=date(2024, 1, 2), baseline_draws=1, tags=["r3"])

# --- Round 1 (pre-registered together) --------------------------------------------------------
register(Experiment(
    "r3-tp-v1",
    "H1: trend pullback (in play: relvol>=1.5, >=0.3 ADR from open; pullback to EMA20/VWAP + reversal bar; "
    "stop >=0.5%/0.15 ADR beyond pullback low; 2R) earns net >= +0.05R, beats the clean baseline, cost < 0.06R",
    strategies=lambda: [TrendPullback()],
    **FAST,
))
register(Experiment(
    "r3-gap-go",
    "H2: gap-and-go (|gap|>=1.5% and >=0.3 ADR, relvol>=2, first OR break with the gap, gap unfilled; "
    "stop far side of OR clipped to 0.5%..0.6 ADR; 2R) earns positive net R",
    strategies=lambda: [GapPlay(GapParams(mode="go"))],
    **FAST,
))
register(Experiment(
    "r3-gap-fill",
    "H3: failed-gap fade (same gaps; first OR break against the gap, <=50% filled; stop beyond day extreme; "
    "target prior close, RR>=1) earns positive net R",
    strategies=lambda: [GapPlay(GapParams(mode="fill"))],
    **FAST,
))

# --- Round 2 (pre-registered after seeing only r3-tp-v1's headline: net -0.022R, edge +0.021R, ns) ---
register(Experiment(
    "r3-tp-strong",
    "H4: restricting the pullback to strongly in-play days (relvol>=2.5, >=0.6 ADR from open) raises net R "
    "vs r3-tp-v1 (prior: trend persistence is strongest on high-volume trend days, where reversion loses)",
    strategies=lambda: [TrendPullback(TrendPullbackParams(min_rel_volume=2.5, min_trend_adr=0.6))],
    **FAST,
))
register(Experiment(
    "r3-tp-gap",
    "H5: requiring an opening gap >=1% in the trend direction (gap-and-go pullback) raises net R vs r3-tp-v1",
    strategies=lambda: [TrendPullback(TrendPullbackParams(min_gap_pct=1.0))],
    **FAST,
))

# --- Round 3 (pre-registered after rounds 1-2 were all null) ---------------------------------------
# H6 (offline analysis of the r3-tp-v1 dataset, no new build): trades aligned with SPY's direction since
# the open (sign of x_mkt_ret_since_open_pct == trade side) have higher net R than misaligned ones, and
# the aligned subset has net R > 0 with a CI excluding 0.
# Confirmation on the full universe (109 symbols, 3 baseline draws) of the primary spec and the best
# point estimate. Prediction: both stay within +/-0.05R of zero (no edge), with negative daily
# correlation to VWAP reversion.
FULL = dict(start=date(2024, 1, 2), baseline_draws=3, tags=["r3", "full"])
register(Experiment(
    "r3-tp-v1-full",
    "Confirm r3-tp-v1 (H1) on the full universe with 3 baseline draws",
    strategies=lambda: [TrendPullback()],
    **FULL,
))
register(Experiment(
    "r3-tp-strong-full",
    "Confirm r3-tp-strong (H4) on the full universe with 3 baseline draws",
    strategies=lambda: [TrendPullback(TrendPullbackParams(min_rel_volume=2.5, min_trend_adr=0.6))],
    **FULL,
))
