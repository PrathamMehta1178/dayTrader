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
