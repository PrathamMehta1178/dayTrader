"""R2 (issue #43): entry filters with priors, and a fair re-test of ORB.

Hypotheses were written down (here and in the PR body) before each run. Fast runs use every
third symbol of the research universe (36 names), 2024-01-02 onward, one baseline draw; the best
variants are confirmed on the full universe with three draws. Thresholds are round numbers chosen
from the diagnosis in docs/RESEARCH.md, not tuned.
"""

from __future__ import annotations

from datetime import date

from ..strategies import OpeningRangeBreakout, VWAPReversion
from ..strategies.confirm import ConfirmedVWAPReversion
from ..strategies.filters import (
    FilteredStrategy,
    GapFilter,
    RangeExpansionFilter,
    RelVolumeCap,
    SpyTrendFilter,
    StretchCap,
)
from ..strategies.orb_fade import FailedBreakoutFade
from .experiments import Experiment, register
from .universe import UNIVERSE_FILE, load_universe

START = date(2024, 1, 2)


def _fast() -> list[str]:
    return load_universe()[::3] if UNIVERSE_FILE.exists() else []


def _fast_exp(name: str, description: str, strategies) -> Experiment:
    return register(Experiment(name, description, strategies=strategies, start=START, symbols=_fast() or None,
                               baseline_draws=1, tags=["r2", "fast"]))


def _trend_filters():
    return [StretchCap(6.0), RelVolumeCap(2.0), SpyTrendFilter(0.25), GapFilter(0.5), RangeExpansionFilter(1.0)]


# H0: control. Default ORB + VWAP on the same fast subset, so every filter has a like-for-like comparison.
_fast_exp("r2-ctrl", "H0 control: default ORB + VWAP on the fast subset (36 symbols, 2024-)",
          lambda: [OpeningRangeBreakout(), VWAPReversion()])

# H1-H5: one prior-driven trend-day filter at a time on VWAP reversion.
_fast_exp("r2-vwap-stretch6", "H1: VWAP with |stretch| <= 6 ATR. Huge stretches are trend days; expect net R up vs control VWAP",
          lambda: [FilteredStrategy(VWAPReversion(), [StretchCap(6.0)])])
_fast_exp("r2-vwap-relvol2", "H2: VWAP with rel volume <= 2x. Heavy volume = news/trend day; expect net R up",
          lambda: [FilteredStrategy(VWAPReversion(), [RelVolumeCap(2.0)])])
_fast_exp("r2-vwap-spy", "H3: VWAP, skip when SPY is >0.25% from its VWAP in the stretch direction (fading a market move)",
          lambda: [FilteredStrategy(VWAPReversion(), [SpyTrendFilter(0.25)])])
_fast_exp("r2-vwap-gap", "H4: VWAP, skip days with |gap| >= 0.5 x ADR(10) (news days trend)",
          lambda: [FilteredStrategy(VWAPReversion(), [GapFilter(0.5)])])
_fast_exp("r2-vwap-range", "H5: VWAP, skip when the day's range so far >= 1.0 x ADR(10) (expansion/trend day)",
          lambda: [FilteredStrategy(VWAPReversion(), [RangeExpansionFilter(1.0)])])

# H6: confirmation entry, aimed directly at 'entries are too early'.
_fast_exp("r2-vwap-confirm", "H6: VWAP confirmation entry: enter on the first close beyond the signal bar's high/low within 10 bars, "
          "void if the stop is touched first. Expect edge vs baseline to rise from negative toward >= 0",
          lambda: [ConfirmedVWAPReversion()])

# H7: all five trend-day filters together (no tuning; same thresholds as H1-H5).
_fast_exp("r2-vwap-trendday", "H7: VWAP with all five trend-day filters (H1-H5 thresholds)",
          lambda: [FilteredStrategy(VWAPReversion(), _trend_filters())])

# H8: ORB with SPY alignment.
_fast_exp("r2-orb-spy", "H8: ORB only trades with SPY on the same side of its VWAP; expect ORB net R and edge vs baseline up",
          lambda: [FilteredStrategy(OpeningRangeBreakout(), [SpyTrendFilter(mode='align')])])

# H9: fade failed ORB breakouts.
_fast_exp("r2-orb-fade", "H9: fade failed opening-range breakouts (first close back inside), target OR mid; expect net R > 0",
          lambda: [FailedBreakoutFade()])
