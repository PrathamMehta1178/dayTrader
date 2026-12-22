"""R1 (#42): stops, targets and timeframe vs cost and noise.

Hypotheses are written here and committed BEFORE each experiment is run (see git history).
Fast iteration set: every 3rd research-universe symbol (36), 2024-01-02 onward, 1 baseline draw.
Only the best 1-2 variants are confirmed on the full universe with 3 baseline draws.
"""

from __future__ import annotations

from datetime import date

from ..exits import ExitPolicy
from ..strategies import OpeningRangeBreakout, Strategy, VWAPReversion
from ..strategies.stops import StopParams, WiderStops
from ..strategies.timeframe import OnTimeframe
from .experiments import Experiment, register
from .universe import load_universe

try:
    FAST = load_universe()[::3]
except FileNotFoundError:  # no universe file in this checkout: experiments fail loudly when run
    FAST = ["__no_research_universe__"]

FAST_KW = dict(symbols=FAST, start=date(2024, 1, 2), baseline_draws=1, tags=["r1", "fast"])

# Cost floor: risk wide enough that a stopped round trip costs <= 0.05R under the default cost model.
FLOOR = 0.05


def floor_only() -> list[Strategy]:
    return [
        WiderStops(OpeningRangeBreakout(), StopParams(max_cost_r=FLOOR, target="scale")),
        WiderStops(VWAPReversion(), StopParams(max_cost_r=FLOOR, target="keep")),
    ]


def adr_stops() -> list[Strategy]:
    return [
        WiderStops(OpeningRangeBreakout(), StopParams(adr_frac=0.4, max_cost_r=FLOOR, target="scale")),
        WiderStops(VWAPReversion(), StopParams(adr_frac=0.4, max_cost_r=FLOOR, target="keep")),
    ]


def atr15_stops() -> list[Strategy]:
    return [
        WiderStops(OpeningRangeBreakout(), StopParams(atr_minutes=15, atr_mult=3.0, max_cost_r=FLOOR, target="scale")),
        WiderStops(VWAPReversion(), StopParams(atr_minutes=15, atr_mult=3.0, max_cost_r=FLOOR, target="keep")),
    ]


def tf5() -> list[Strategy]:
    return [OnTimeframe(OpeningRangeBreakout(), 5), OnTimeframe(VWAPReversion(), 5)]


def tf5_floor() -> list[Strategy]:
    return [
        WiderStops(OnTimeframe(OpeningRangeBreakout(), 5), StopParams(max_cost_r=FLOOR, target="scale")),
        WiderStops(OnTimeframe(VWAPReversion(), 5), StopParams(max_cost_r=FLOOR, target="keep")),
    ]


register(Experiment(
    "r1-ref",
    "R1 reference: default ORB + VWAP on the fast set (36 symbols, 1 draw). Not a hypothesis; "
    "the comparison point for every r1- variant.",
    **FAST_KW,
))
register(Experiment(
    "r1-floor",
    "H1: widen every stop to the cost floor (stopped round trip <= 0.05R; ~0.8% of price at 2 bps), "
    "VWAP target kept at VWAP, ORB keeps its 2R multiple. Expect cost_r to fall from ~0.13 to <0.05R "
    "and net R to rise by most of that, but gross edge to stay ~0, so net CI still includes 0 or is < 0.",
    strategies=floor_only,
    **FAST_KW,
))
register(Experiment(
    "r1-adr",
    "H2: stop = max(strategy stop, 0.4 x 14-day average daily range, cost floor). Daily MFE/MAE ~2.3R "
    "says stops sit in noise; a daily-scale stop should cut stop-outs of trades that later work. "
    "Expect net R > r1-floor and fewer stopped trades; edge vs baseline still CI-includes-0.",
    strategies=adr_stops,
    **FAST_KW,
))
register(Experiment(
    "r1-atr15",
    "H3: stop = max(strategy stop, 3 x 15-min ATR, cost floor). Intraday-scale alternative to H2; "
    "expect between r1-floor and r1-adr.",
    strategies=atr15_stops,
    **FAST_KW,
))
register(Experiment(
    "r1-tf5",
    "H4: same strategies and params on 5-min bars (signals at the bucket close, trading on 1-min). "
    "Thresholds in ATR units now mean 5-min ATR (~2x larger moves), so fewer, larger setups with "
    "naturally wider stops. Expect fewer trades/day, lower cost_r (<0.08R), net R closer to 0.",
    strategies=tf5,
    **FAST_KW,
))
register(Experiment(
    "r1-tf5-floor",
    "H5: 5-min signals + the 0.05R cost floor. Expect cost_r < 0.05R; net depends on gross edge.",
    strategies=tf5_floor,
    **FAST_KW,
))
register(Experiment(
    "r1-floor-partial",
    "H6: r1-floor entries/stops + exit policy: sell half at +1R, stop to breakeven on the rest. "
    "Diagnosis: many stopped trades were +0.5-1R first. Expect higher hit rate, lower variance, "
    "net R within +-0.03R of r1-floor (exits are not the main lever).",
    strategies=floor_only,
    exit_policy=ExitPolicy(partial_at_r=1.0, partial_frac=0.5, breakeven_after_partial=True),
    **FAST_KW,
))
register(Experiment(
    "r1-floor-trail",
    "H7: r1-floor + trailing stop: once +1R, trail the best price by 1R. Expect similar to H6.",
    strategies=floor_only,
    exit_policy=ExitPolicy(trail_after_r=1.0, trail_r=1.0),
    **FAST_KW,
))
register(Experiment(
    "r1-floor-stale",
    "H8: r1-floor + time stop: exit at bar 30 if the trade has not reached +0.5R. Losers that go "
    "nowhere are cut before the full stop; expect avg loss smaller, net R slightly above r1-floor.",
    strategies=floor_only,
    exit_policy=ExitPolicy(stale_bars=30, stale_min_r=0.5),
    **FAST_KW,
))

# --- Confirmation on the full universe (registered after the fast-set results above were seen) ---
register(Experiment(
    "r1-adr-full",
    "Confirm H2 (best fast-set variant: net -0.040R, edge -0.008R) on all 109 symbols, 3 draws. "
    "Expect net about -0.04R with the CI excluding 0 (cost ~0.035R, gross ~0): the cost problem is "
    "fixed in R terms but there is no gross edge to keep.",
    strategies=adr_stops,
    tags=["r1", "confirm"],
))
