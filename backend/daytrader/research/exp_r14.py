"""R14 rules: can we tell by 10:00 which days R12's QQQ momentum will pay? Written and committed before any result was seen.

Question (from the user, issue #86): using only what is known by 10:00 ET, can we flag the days on which the R12 QQQ
intraday-momentum rule pays, well enough that trading only flagged days, or sizing up on them, beats taking every
signal after costs? R12's model gate failed this on unseen years and skipped all ten best days. R14 tries simple,
inspectable inputs instead.

DATA. R12's QQQ minute bars (`r12.load_index("QQQ")`: 2016-2023 yearly files, 2024-01-02..2026-09-30 daily files), the
R10 snapshot of point-in-time S&P 500 members (`panel.load_snapshot`), FRED's VIXCLS (downloaded once, requested only up
to 2026-09-30, cache folder `r14_index`), and the literal event tables below. Nothing dated on or after 2026-10-01 is
requested, loaded or stored; every frame goes through `panel.check_no_holdout`. No `--final`.

UNIT. One row per QQQ session on which R12's rules are evaluated: a full session (at least 380 minute bars, the
`noise_trades` rule; early closes are skipped) whose 14-day band exists, from the first session on which every
history-based input below is defined. A session without any trade is a row with money target 0.

TARGETS.
 - money: the day's net bps of R12's noise-area trades at the ten clock offsets (`r12.pooled`, `r12.OFFSETS`), 1 bp round
   trip, capital split evenly over the clocks (`r12.daily`). Every one of these trades is decided at 10:00 or later and
   filled at the next minute's open, so nothing traded is known when the inputs are.
 - plain (descriptive only, never judged): 1 if |close / price at 10:00 - 1| > the mean |close / open - 1| of the 14
   previous sessions, else 0. Price at 10:00 = close of the 09:59 bar.

INPUTS. "Today" = only bars stamped before 10:00 (minutes 09:30..09:59); everything else from earlier sessions only.
14-day / 20-day means are over the previous 14 / 20 sessions in the minute data (early closes included), never today.
  gap        open / prior close - 1 (open = 09:30 bar's open, prior close = last bar of the previous session)
  gap_rel    |gap| / 14-day mean |gap|
  r30        price at 10:00 / open - 1
  r30_rel    |r30| / 14-day mean |r30|
  range_rel  (09:30-09:59 high - low) / open, over its 14-day mean
  rvol       09:30-09:59 volume / its 20-day mean
  adr14      14-day mean of (session high - low) / session close
  vix        the last VIXCLS value dated before today (FRED dates a value by the close it records)
  nr7        1 if yesterday's high - low is the smallest of the last 7 sessions (yesterday and the 6 before; ties count)
  fomc       1 on the statement day of a regularly scheduled FOMC meeting (FOMC table below)
  cpi        1 on a CPI release day (CPI table below; released 08:30, before the open)
  opex       1 on monthly options expiry: the third Friday of the month, or the session before it if that Friday is a holiday
  monday     1 on Mondays
  friday     1 on Fridays (weekday enters as these two flags; the five-weekday table is reported, not tested)
  holiday    1 if the previous or next weekday is a market holiday (a weekday with no QQQ session), or the previous or next
             session is a short session (fewer than 380 bars)
  breadth    share of that day's point-in-time S&P 500 members (SPY excluded) whose price at 10:00 (snapshot `p1000`) is above
             their open, among members with both prices. A session is covered if at least 90% of its members have both. Coverage
             (covered sessions / unit sessions) is reported per year. Pre-registered rule: if any year 2016-2026 is below 90%, breadth
             is dropped from every step.
Missing values (VIX, breadth): left out of that input's Step A table; set to the 2016-21 mean in Steps B and C.

PERIODS. Fit and choose on 2016-01-04..2021-12-31 only. Judge, frozen, on 2022-01-03..2023-12-29 and 2024-01-02..2026-09-30.

STEP A (2016-21 only). For each input: terciles at the 2016-21 33.3% / 66.7% quantiles (yes / no for the flags). Per group:
n, mean money target with a 95% interval (2,000 resamples of whole calendar months, seed 0, percentile) and the share of plain-
target days. Test per input: top tercile minus bottom tercile (yes minus no) of the money target, standard error from the month
bootstrap, two-sided normal p-value. Holm over the 16 inputs (15 if breadth is dropped) at 0.05. Survivors keep the sign of
their difference.

STEP B (fit on 2016-21 only, then frozen).
 - ridge: target = money target winsorized at its 2016-21 1st / 99th percentiles (fitting only), inputs standardized by their
   2016-21 mean and sd. Penalty from alpha in (0.1, 1, 10, 100, 1,000, 10,000, 100,000), chosen by expanding-window
   time-series CV inside 2016-21: validate on each of 2018, 2019, 2020, 2021, training on all earlier unit days (scaling and
   winsorizing refit on each training part), lowest mean validation MSE wins (ties: larger alpha). Refit on all of 2016-21.
 - logistic (reported only, never judged): L2 logistic regression of the plain target on the same inputs, C in
   (0.001, 0.01, 0.1, 1, 10) by the same CV on log loss. Coefficients and AUC per period are reported.
 - equal weight: mean over the Step A Holm survivors of sign x standardized input. If none survive, this is reported and only
   the ridge goes to Step C.

STEP C (judging, frozen scores). Tercile cutoffs at the 2016-21 33.3% / 66.7% quantiles of each score's own 2016-21 values.
"Every signal" = all R12 trades at 1x. Uses:
 - filter: trade only top-third days at 1x
 - sizing: 2x on top-third days, 1x on the middle third, 0.5x on the bottom third
Account: $100,000, R12's convention (the whole account per trade, ten clocks averaged, `r12.daily` with size), no compounding
inside a day; worst drop from a compounding account over 2022-01-03..2026-09-30.

PASS BAR (each use, each score, all of):
 (a) the use's total net beats every signal in 2022-23 and in 2024-26 (1 bp round trip)
 (b) the month-block bootstrap (2,000 resamples, seed 0) 95% interval of the mean daily difference (use minus every signal) over
     2022-01-03..2026-09-30 is above zero
 (c) (a) still holds at 2 bp round trip
 (d) (a) still holds with the 10 best every-signal days of 2022-26 removed from both series
 (e) sizing only: its worst drop is no deeper than 1.5x every signal's worst drop
Also reported: the share of the 20 best every-signal days in each period that were flagged top third; the share of flagged days
that lost (money target < 0, among flagged days with at least one trade); results by year; the number of configurations tried
(16 Step A tests, 7 + 5 CV candidates, the final scores, and every Step C run, all counted and logged to docs/experiments.csv).

CAVEAT. QQQ momentum itself was picked in R12 with 2022-26 in view, so the judging years are unseen for these scores but not for
the strategy. A pass would be a lead, not proof.

PREDICTION. The inputs predict the size of the day's move (plain target: Step A spreads and logistic AUC clearly above 0.5) but
not whether momentum pays; at most one or two Holm survivors; the frozen scores give a small gain that misses the interval bar (b);
news shocks such as 2025-04-09 are not flagged top third. No configuration passes.

SOURCES (read 2026-12-26).
 FOMC: federalreserve.gov, https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm (2021-2026) and
   https://www.federalreserve.gov/monetarypolicy/fomchistorical2016.htm .. fomchistorical2020.htm. Statement date = the last day of
   each regularly scheduled meeting, read from the statement's press-release address (monetaryYYYYMMDDa), which matched the last
   meeting day in every case. The scheduled meeting of 2020-03-17/18 was cancelled (the Committee met on Sunday 2020-03-15), so 2020
   has seven. Left out as unscheduled, not known before 10:00: 2019-10-11, 2020-03-03, 2020-03-15, 2020-03-23 and notation votes.
 CPI: bls.gov archive of CPI news releases, https://www.bls.gov/bls/news-release/cpi.htm. The page prints no dates; each release
   date is the MMDDYYYY code in the release's file name (for example cpi_02192016.htm = 2016-02-19, January 2016 CPI). The October
   2025 CPI was not published (2025 lapse in appropriations); the September 2025 CPI came out late, on 2025-10-24. The release for
   September 2026 (2026-10-14) is in the holdout and is left out. No date could not be verified, so none is listed as missing.
"""

from __future__ import annotations

from datetime import date

FIRST, LAST = date(2016, 1, 4), date(2026, 9, 30)
COST, COST2 = 1.0, 2.0  # bps per round trip
BOOT, SEED = 2000, 0
ALPHAS = (0.1, 1.0, 10.0, 100.0, 1_000.0, 10_000.0, 100_000.0)
CS = (0.001, 0.01, 0.1, 1.0, 10.0)
CV_YEARS = (2018, 2019, 2020, 2021)
SIZES = {"filter": (0.0, 0.0, 1.0), "sizing": (0.5, 1.0, 2.0)}  # bottom, middle, top third
INPUTS = ("gap", "gap_rel", "r30", "r30_rel", "range_rel", "rvol", "adr14", "vix", "nr7", "fomc", "cpi", "opex", "monday", "friday",
          "holiday", "breadth")
FLAGS = ("nr7", "fomc", "cpi", "opex", "monday", "friday", "holiday")
BREADTH_MIN = 0.90
BEST_DROP, BEST_SHARE = 10, 20
MAX_DROP = 1.5

FOMC = tuple(date.fromisoformat(d) for d in """
2016-01-27 2016-03-16 2016-04-27 2016-06-15 2016-07-27 2016-09-21 2016-11-02 2016-12-14
2017-02-01 2017-03-15 2017-05-03 2017-06-14 2017-07-26 2017-09-20 2017-11-01 2017-12-13
2018-01-31 2018-03-21 2018-05-02 2018-06-13 2018-08-01 2018-09-26 2018-11-08 2018-12-19
2019-01-30 2019-03-20 2019-05-01 2019-06-19 2019-07-31 2019-09-18 2019-10-30 2019-12-11
2020-01-29 2020-04-29 2020-06-10 2020-07-29 2020-09-16 2020-11-05 2020-12-16
2021-01-27 2021-03-17 2021-04-28 2021-06-16 2021-07-28 2021-09-22 2021-11-03 2021-12-15
2022-01-26 2022-03-16 2022-05-04 2022-06-15 2022-07-27 2022-09-21 2022-11-02 2022-12-14
2023-02-01 2023-03-22 2023-05-03 2023-06-14 2023-07-26 2023-09-20 2023-11-01 2023-12-13
2024-01-31 2024-03-20 2024-05-01 2024-06-12 2024-07-31 2024-09-18 2024-11-07 2024-12-18
2025-01-29 2025-03-19 2025-05-07 2025-06-18 2025-07-30 2025-09-17 2025-10-29 2025-12-10
2026-01-28 2026-03-18 2026-04-29 2026-06-17 2026-07-29 2026-09-16
""".split())

CPI = tuple(date.fromisoformat(d) for d in """
2016-02-19 2016-03-16 2016-04-14 2016-05-17 2016-06-16 2016-07-15 2016-08-16 2016-09-16 2016-10-18 2016-11-17 2016-12-15
2017-01-18 2017-02-15 2017-03-15 2017-04-14 2017-05-12 2017-06-14 2017-07-14 2017-08-11 2017-09-14 2017-10-13 2017-11-15 2017-12-13
2018-01-12 2018-02-14 2018-03-13 2018-04-11 2018-05-10 2018-06-12 2018-07-12 2018-08-10 2018-09-13 2018-10-11 2018-11-14 2018-12-12
2019-01-11 2019-02-13 2019-03-12 2019-04-10 2019-05-10 2019-06-12 2019-07-11 2019-08-13 2019-09-12 2019-10-10 2019-11-13 2019-12-11
2020-01-14 2020-02-13 2020-03-11 2020-04-10 2020-05-12 2020-06-10 2020-07-14 2020-08-12 2020-09-11 2020-10-13 2020-11-12 2020-12-10
2021-01-13 2021-02-10 2021-03-10 2021-04-13 2021-05-12 2021-06-10 2021-07-13 2021-08-11 2021-09-14 2021-10-13 2021-11-10 2021-12-10
2022-01-12 2022-02-10 2022-03-10 2022-04-12 2022-05-11 2022-06-10 2022-07-13 2022-08-10 2022-09-13 2022-10-13 2022-11-10 2022-12-13
2023-01-12 2023-02-14 2023-03-14 2023-04-12 2023-05-10 2023-06-13 2023-07-12 2023-08-10 2023-09-13 2023-10-12 2023-11-14 2023-12-12
2024-01-11 2024-02-13 2024-03-12 2024-04-10 2024-05-15 2024-06-12 2024-07-11 2024-08-14 2024-09-11 2024-10-10 2024-11-13 2024-12-11
2025-01-15 2025-02-12 2025-03-12 2025-04-10 2025-05-13 2025-06-11 2025-07-15 2025-08-12 2025-09-11 2025-10-24 2025-12-18
2026-01-13 2026-02-13 2026-03-11 2026-04-10 2026-05-12 2026-06-10 2026-07-14 2026-08-12 2026-09-11
""".split())

assert all(FIRST <= d <= LAST for d in FOMC + CPI)
