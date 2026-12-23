"""R6b: is the RSI(2) long edge real, or market drift? GitHub issue #52 (R6 follow-up).

Background (R6, dev 2024-01-02 .. 2026-09-30, 109 liquid names): r6-rsi2moc-long (RSI(2) < 10 above
SMA200, decided 15:50, market-on-close entry, exit next open after a close > SMA5 or 10 closes,
2.5 ATR stop) made +0.072R [+0.031, +0.109] on 2,210 trades; edge vs the random-day baseline
+0.041R [-0.002, +0.083]; 23/33 months positive; 2025H1 slightly negative. Below the +0.10R bar.
Confounds: survivorship (today's liquid names), the 2024-26 bull market, long-only.

Protocol: dev period only for the stock universe; the locked holdout (2026-10-01 onward) is never
loaded (daily caches end 2026-09-30; minute data is requested only up to DEV_END). One extra data
source is used: daily index bars from 2016 to 2023-12-29 (data/daily.get_daily_bars_archive, a
separate cache that cannot contain later rows). That period is BEFORE the dev period, so it is a
genuine out-of-sample check in time, and on indices there is no survivorship. Everything below was
written and committed before any R6b run. The R6 numbers above were known when it was written.

Measurement (research/r6b.py), for every experiment:
- R and bps of position value: gross bps, cost bps, net bps per trade (R1 showed R can mislead).
- Market-adjusted: for each trade, SPY's return over the same window (SPY bought at the same
  open/close the trade entered at, sold at the same open/close it exited at; for an intraday stop
  exit, SPY's price in the minute the stock first touched the stop, or SPY's close if no minute data
  (archive) - flagged). excess = net bps - SPY bps (beta 1) and net bps - beta x SPY bps, with beta
  from 250 prior daily returns (through the day before the signal; causal). SPY is charged no cost
  (a hedge would pay ~1 bp; ignored, so excess is slightly flattering).
- CIs: bootstrap by signal day (as the harness) and by calendar week (trades a few days apart
  overlap in time, so the day bootstrap is too narrow; the week CI is the one used for verdicts).
- Months / half-years positive for net and for excess.

PRE-REGISTERED TESTS (2026-12-23)
---------------------------------
T1 market-adjusted (main cell = r6-rsi2moc-long, re-run unchanged). Expected: SPY over a ~3-4
   session hold in 2024-26 is roughly +20..+30 bps and beta ~1.2, so most of the ~40 bps net per
   trade is market. Prediction: beta-adjusted excess +5..+20 bps (~+0.01..+0.03R), week CI
   INCLUDING 0. If the excess CI excludes 0, the edge is not just drift.
T2 indices, dev (r6b-idx-moc: the same H6 rule on SPY, QQQ, IWM, DIA; r6b-idx-open: H2 next-open
   rule). No survivorship. Few trades (~15-25 per index); 20 random-day draws per signal.
   Prediction: positive net bps, CI including 0 (too few trades to tell).
T3 indices, pre-dev archive 2016-11-01 .. 2023-12-29 (r6b-idxhist-rsi{5,10,15}: H2 next-open
   rule; MOC needs minute bars, which the archive lacks). No survivorship, 7 years, includes the
   2018 Q4, 2020 and 2022 drawdowns. The widely published RSI(2) index effect is expected to have
   decayed but persisted. Prediction: rsi10 net +15..+40 bps per trade, edge vs the random-day
   baseline (same exit mechanics on random days, which carries the same overnight/drift exposure)
   > 0; CI may or may not exclude 0 (~500 pooled trades, correlated across the four indices).
T4 survivorship proxies on the main cell's trades (slices of r6-rsi2moc-long, not new rules):
   S1 names in the bottom third of trailing 252-session return as of 2023-12-29 (weak at the
      start; a survivorship-free universe would be fuller of these);
   S2 names in the bottom third of 2023 median dollar volume (smallest at the start);
   S3 DIAGNOSTIC, uses future data: terciles of dev-period buy-and-hold return. If the edge
      (net and excess) lives only in the top tercile (the period's winners), it is drift /
      survivorship. Names without 252 sessions before 2024 ("young") are reported separately.
   Prediction: S1/S2 net lower than all, excess near 0; S3 net rises strongly with tercile,
   excess much flatter.
T5 robustness neighbourhood, not tuning (whole grid reported, none picked): RSI(2) entry
   threshold 5 / 10 / 15 x execution {H2 next-open entry & exit, H6 MOC entry & next-open exit,
   H7 MOC entry & MOC exit} = 9 cells on the 109 names (the three rsi10 cells are the R6
   experiments, re-run unchanged as reproductions). Prediction: all 9 net > 0, per-trade bps rising
   as the threshold falls (deeper pullbacks), trades ~1.4k / 2.2k / 3k for 5 / 10 / 15. A
   knife-edge would be rsi10 positive with 5 or 15 near 0.

VERDICT RULES (pre-registered)
- "real edge": T1 beta-adjusted excess > 0 with the WEEK-clustered 95% CI excluding 0; AND T3
  rsi10 edge vs the random-day baseline > 0 in bps with the week CI excluding 0; AND >= 7 of 9 T5
  cells with positive beta-adjusted excess; AND T4 S1 and S2 excess >= 0.
- "drift": T1 excess week CI includes 0 with point estimate < +0.02R, AND T3 not significant.
- otherwise "inconclusive".
Holdout: R6b cannot by itself justify the one-time holdout look. The success bar (net >= +0.10R,
CI excluding 0, >= 300 trades, 2/3 months, both half-years) is judged on the pre-registered main
cell only (+0.072R in R6: fails). No grid cell is promoted to "the result". If T1-T5 say "real
edge", the recommendation is a new pre-registered variant (e.g. market-hedged or index-only), not
the holdout.

RESULTS (2026-12-23, added after the runs; details in docs/RESEARCH.md "R6b summary")
T1: main cell net +63 bps/trade, SPY over the same windows +40 bps (beta 1.24); beta-adjusted
    excess +10.7 bps, week CI [-11.2, +31.9], = -0.000R. As predicted.
T2: indices 2024-26 net +65 bps, +47 bps vs random days (CI above 0), but excess vs SPY ~0.
T3: indices 2016-11..2023-12, rsi10: net +7 bps (gross +17, cost 10), +5.5 bps vs random days
    [-22, +28]. Below the prediction; the dev-period index edge does not replicate.
T4: weakest third at the start nets +7 bps with negative excess; the result sits in the period's
    winners (S3). T5: all 9 cells net > 0, smooth; beta-adjusted excess CI includes 0 in all 9.
Verdict by the rules above: DRIFT. No holdout look.
"""

from __future__ import annotations

from datetime import date

from ..data.daily import ARCHIVE_END
from ..strategies.daily_swing import RSI2MeanReversion, RSI2MeanReversionMOC, RSI2Params
from .daily import DAILY_COST, daily_builder, load_archive_frame, moc_builder
from .exp_r6 import DEV_END
from .experiments import Experiment, register

INDICES = ["SPY", "QQQ", "IWM", "DIA"]
HIST_START = date(2016, 11, 1)
GRID_THRESHOLDS = (5.0, 10.0, 15.0)
INDEX_DRAWS = 20

# The three rsi10 cells of the T5 grid are the R6 experiments (r6-rsi2-long, r6-rsi2moc-long,
# r6-rsi2moc2-long); only the 5 and 15 cells are new.
GRID = {  # (threshold, execution) -> experiment name
    (10.0, "open"): "r6-rsi2-long",
    (10.0, "moc"): "r6-rsi2moc-long",
    (10.0, "moc2"): "r6-rsi2moc2-long",
}
for _t in (5.0, 15.0):
    _p = RSI2Params(side="long", rsi_entry=_t)
    _n = int(_t)
    GRID[(_t, "open")] = register(
        Experiment(
            f"r6b-rsi{_n}-open",
            f"R6b T5: as R6 H2 (next-open entry/exit) with RSI(2) < {_n}",
            cost=DAILY_COST,
            end=DEV_END,
            builder=daily_builder(lambda p=_p: [RSI2MeanReversion(p)]),
            tags=["r6b", "daily", "grid"],
        )
    ).name
    GRID[(_t, "moc")] = register(
        Experiment(
            f"r6b-rsi{_n}-moc",
            f"R6b T5: as R6 H6 (MOC entry, next-open exit) with RSI(2) < {_n}",
            cost=DAILY_COST,
            end=DEV_END,
            builder=moc_builder(lambda p=_p: [RSI2MeanReversionMOC(p)]),
            tags=["r6b", "daily", "moc", "grid"],
        )
    ).name
    GRID[(_t, "moc2")] = register(
        Experiment(
            f"r6b-rsi{_n}-moc2",
            f"R6b T5: as R6 H7 (MOC entry and exit) with RSI(2) < {_n}",
            cost=DAILY_COST,
            end=DEV_END,
            builder=moc_builder(lambda p=_p: [RSI2MeanReversionMOC(p, moc_exit=True)]),
            tags=["r6b", "daily", "moc", "grid"],
        )
    ).name

register(
    Experiment(
        "r6b-idx-moc",
        "R6b T2: R6 H6 rule (RSI(2)<10 > SMA200, MOC entry) on SPY, QQQ, IWM, DIA; 20 baseline draws",
        cost=DAILY_COST,
        end=DEV_END,
        symbols=INDICES,
        baseline_draws=INDEX_DRAWS,
        builder=moc_builder(lambda: [RSI2MeanReversionMOC(RSI2Params(side="long"))]),
        tags=["r6b", "daily", "moc", "index"],
    )
)
register(
    Experiment(
        "r6b-idx-open",
        "R6b T2: R6 H2 rule (RSI(2)<10 > SMA200, next-open entry) on SPY, QQQ, IWM, DIA; 20 baseline draws",
        cost=DAILY_COST,
        end=DEV_END,
        symbols=INDICES,
        baseline_draws=INDEX_DRAWS,
        builder=daily_builder(lambda: [RSI2MeanReversion(RSI2Params(side="long"))]),
        tags=["r6b", "daily", "index"],
    )
)
HIST = {}
for _t in GRID_THRESHOLDS:
    _p = RSI2Params(side="long", rsi_entry=_t)
    HIST[_t] = register(
        Experiment(
            f"r6b-idxhist-rsi{int(_t)}",
            f"R6b T3: R6 H2 rule with RSI(2) < {int(_t)} on SPY, QQQ, IWM, DIA, pre-dev archive 2016-11..2023-12",
            cost=DAILY_COST,
            start=HIST_START,
            end=ARCHIVE_END,
            symbols=INDICES,
            baseline_draws=INDEX_DRAWS,
            builder=daily_builder(lambda p=_p: [RSI2MeanReversion(p)], loader=load_archive_frame),
            tags=["r6b", "daily", "index", "archive"],
        )
    ).name

MAIN = "r6-rsi2moc-long"
ALL = [GRID[(t, x)] for t in GRID_THRESHOLDS for x in ("open", "moc", "moc2")] + ["r6b-idx-moc", "r6b-idx-open"] + [
    HIST[t] for t in GRID_THRESHOLDS
]
