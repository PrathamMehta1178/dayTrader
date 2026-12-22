"""R6: longer horizon (hold to the close, daily-bar swings) vs costs. GitHub issue #52.

Question: every intraday track found raw edges of ~0.03R that costs of 0.06-0.14R per trade erase.
Costs are a roughly fixed few bps per side, so holding for hours or days should make them a small
share of the move (daily ATR ~1.5-2% of price vs 1-min ATR ~0.1%). Does anything then survive?

Protocol: dev period only (2024-01-02 .. 2026-09-30; data after 2026-09-30 is never loaded, so
open daily trades are closed at the last dev close). Hypotheses below were committed before any
run. Max 3 rounds, no parameter fishing. Success criteria as in docs/RESEARCH.md.

Costs (stated): ORB hold-to-close uses the standard intraday model (costs.DEFAULT_COST:
max(2 bps, 10% of 1-min ATR) per side). Daily strategies pay a flat 5 bps per side
(research.daily.DAILY_COST) on entry and on every exit (all exits are market orders).
R = planned risk per share. Overnight gaps through a stop exit at the open.

ROUND 1 (pre-registered 2026-12-21)
-----------------------------------
H1 r6-orb-hold-close: default ORB entries (15-min range, rel vol >= 1.5, VWAP side, width
   0.25-2.5%), stop at the OR midpoint, NO target, exit 3:55pm. Expect gross R to rise above the
   2R-target ORB (-0.00 to +0.05R gross) because trend days run, while cost in R is unchanged
   (~0.06R): net still about -0.05..+0.05R, i.e. likely NOT enough alone (stop is intraday-sized).
H2 r6-rsi2-long: close > SMA200 and RSI(2) < 10 -> buy next open; exit next open after a close
   > SMA5 or after 10 closes; disaster stop 2.5 x ATR14 below the signal close. Expect positive
   gross (well-documented short-term reversal in uptrending large caps) with cost ~0.01-0.02R:
   net > 0, maybe +0.05..+0.15R. Main risk: a 2024-26 bull-market tailwind; the random baseline
   (random days in the next 20 sessions, same exit) controls for that.
H3 r6-rsi2-short: mirror (close < SMA200, RSI(2) > 90, short next open; exit after a close < SMA5
   or 10 closes; 2.5 ATR stop). Expect net <= 0 (shorting pops in downtrends fought the bull market).
H4 r6-breakout-long: close above the highest close of the prior 20 sessions -> buy next open;
   2 x ATR14 stop; exit next open after a close more than 3 ATR below the best close since entry,
   or after 40 closes. Expect small positive net (+0.0..+0.1R): time-series momentum is weak in
   single large caps; most of the gross probably matches the random baseline (market drift).
H5 r6-breakout-short: mirror (close below the lowest close of the prior 20 sessions). Expect <= 0.

Round 1 results (dev): costs fell to 0.014-0.020R (7-21% of |gross|) as hypothesised. RSI(2) long
+0.057R [+0.018, +0.094], edge vs baseline +0.046R [+0.011, +0.082], 24/33 months: real entry
information but below the +0.10R bar. Breakout long +0.272R but the random baseline is +0.294R:
pure long drift, no timing edge. Both shorts negative.

ROUND 2 (pre-registered 2026-12-21, after round 1; one execution question, no parameter changes)
-----------------------------------------------------------------------------------------------
Short-term reversal returns are known to accrue partly overnight; H2 waits for the next open and
gives that up. Test the same RSI(2) long rule decided at ~15:50 from the last minute bar before the
close auction (proxy close; SMA/RSI use real closes through t-1 plus the proxy) and entered
market-on-close (official close + 5 bps). Stop = 2.5 x the previous day's ATR14 below the proxy.
H6 r6-rsi2moc-long: MOC entry, exit as H2 (next open after a close > SMA5, or 10 closes).
   Expect net above H2 by +0.02..+0.05R; still probably < +0.10R.
H7 r6-rsi2moc2-long: MOC entry AND MOC exit (exit decided at 15:50 on proxy > SMA5, filled at that
   close; 10-close time exit at the close). The original Connors execution. Expect similar to H6
   (the exit-side overnight is small once the bounce has happened).
"""

from __future__ import annotations

from datetime import date

from ..strategies.daily_swing import (
    BreakoutParams,
    NDayBreakout,
    RSI2MeanReversion,
    RSI2MeanReversionMOC,
    RSI2Params,
)
from . import hold_close
from .daily import DAILY_COST, daily_builder, moc_builder
from .experiments import Experiment, register

DEV_END = date(2026, 9, 30)

register(
    Experiment(
        "r6-orb-hold-close",
        "R6 H1: ORB entries, no target, hold to 3:55pm (stop active); intraday costs",
        end=DEV_END,
        builder=hold_close.build,
        tags=["r6"],
    )
)
register(
    Experiment(
        "r6-rsi2-long",
        "R6 H2: daily RSI(2)<10 above SMA200, next-open long, exit close>SMA5 or 10d, 2.5ATR stop, 5bps/side",
        cost=DAILY_COST,
        end=DEV_END,
        builder=daily_builder(lambda: [RSI2MeanReversion(RSI2Params(side="long"))]),
        tags=["r6", "daily"],
    )
)
register(
    Experiment(
        "r6-rsi2-short",
        "R6 H3: daily RSI(2)>90 below SMA200, next-open short, exit close<SMA5 or 10d, 2.5ATR stop, 5bps/side",
        cost=DAILY_COST,
        end=DEV_END,
        builder=daily_builder(lambda: [RSI2MeanReversion(RSI2Params(side="short"))]),
        tags=["r6", "daily"],
    )
)
register(
    Experiment(
        "r6-breakout-long",
        "R6 H4: daily 20d closing-high breakout, next-open long, 2ATR stop, 3ATR chandelier, 40d max, 5bps/side",
        cost=DAILY_COST,
        end=DEV_END,
        builder=daily_builder(lambda: [NDayBreakout(BreakoutParams(side="long"))]),
        tags=["r6", "daily"],
    )
)
register(
    Experiment(
        "r6-breakout-short",
        "R6 H5: daily 20d closing-low breakdown, next-open short, 2ATR stop, 3ATR chandelier, 40d max, 5bps/side",
        cost=DAILY_COST,
        end=DEV_END,
        builder=daily_builder(lambda: [NDayBreakout(BreakoutParams(side="short"))]),
        tags=["r6", "daily"],
    )
)

# Round 2
register(
    Experiment(
        "r6-rsi2moc-long",
        "R6 H6: RSI(2)<10 above SMA200 decided 15:50, MOC entry; exit next open after close>SMA5 or 10d; 2.5ATR stop",
        cost=DAILY_COST,
        end=DEV_END,
        builder=moc_builder(lambda: [RSI2MeanReversionMOC(RSI2Params(side="long"))]),
        tags=["r6", "daily", "moc"],
    )
)
register(
    Experiment(
        "r6-rsi2moc2-long",
        "R6 H7: as H6 but the SMA5/time exits are also MOC (decided 15:50, filled at the close)",
        cost=DAILY_COST,
        end=DEV_END,
        builder=moc_builder(lambda: [RSI2MeanReversionMOC(RSI2Params(side="long"), moc_exit=True)]),
        tags=["r6", "daily", "moc"],
    )
)
