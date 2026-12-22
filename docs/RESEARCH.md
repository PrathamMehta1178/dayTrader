# Research: find (or rule out) a real edge

_Living document. Experiment results are appended to the log at the bottom._

## Context
Phases 0-2 are built (data, two rule strategies, labeling, backtester, risk engine, proposal store,
walk-forward ML). Honest result on 12 months / 25 mega-caps / 5,113 setups: the model ranks setups
(test AUC 0.67) but nothing is profitable after costs (test period: -24% unfiltered, -6% ML-filtered).
The user chose to research before building more product. Decisions: broaden the universe (~100 liquid
names, daily "in play" watchlist for live), build a shared harness first, then run experiment tracks
in parallel with subagents in worktrees.

## Diagnosis (from read-only analysis of datasets/y2026.parquet)
1. **Costs dominate.** VWAP-reversion stops are tiny (60% sit at the 0.25% floor), so 2 bps slippage per
   side = **0.14R per trade**, ~5x the raw edge (-0.026R). ORB: 0.06R.
2. **Stops sit inside noise.** Daily MFE and MAE are both ~2.3R (VWAP). 50% of stopped VWAP trades were
   +0.5R first, 28% were +1R. Re-targeting exits alone (0.5R-2R) leaves avg R ~0: exits are not the lever.
3. ~~VWAP entry signal is informative~~ **Corrected by R0:** that comparison let random entries land *before* the signal. With the clean baseline (entries at/after the signal, same costs), the strategies do **worse** than random later entries (edge -0.070R [-0.135, -0.009] on the mega-cap set): entries are too early ("catching a falling knife").
4. **ORB looked no better than random**, but that random baseline allowed entries *before* the breakout
   (biased in random's favour). Needs a clean baseline before judging.
5. **Next-bar-open entry costs ~0R** (-0.001R); the label/backtest mismatch suspected earlier is not the issue.
6. **VWAP reversion loses on trend days:** stretch 3-4.6 ATR +0.12R vs >5.8 ATR about -0.1R; high
   relative volume loses.
7. **ML score is misspecified:** expected R = p·RR-(1-p) favours big-RR setups, but RR > 4.4 realizes -0.14R.
8. **Mostly noise:** overall SE 0.022R; monthly signs flip; subgroup differences of ~0.1R are borderline.
   Mega-caps are a very efficient universe.

## R0. Research harness (main session, first; everything else depends on it)
- **Net-of-cost labels:** label every setup with `backtest.simulate_fill` (next-bar open, slippage, exit
  slippage) so training targets equal what the backtester and live trading would get. Keep `label_setup`
  as the path engine. Add a spread-aware cost: max(fixed bps, k x typical 1-min range).
- **Clean baselines:** random-entry benchmark that draws only from times at or after the signal (or from
  random days), with the same side, stop % and RR. Every experiment reports signal vs baseline.
- **Locked test set:** freeze the most recent ~3 months (2026-10-01 onward) as a final holdout; experiments
  use dev walk-forward only. Log every experiment so we know how many things were tried.
- **Standard report** (`research/report.py`): net avg R with 95% CI (bootstrap by day), trades/day,
  hit rate, by month, by half-year, by side, cost share, vs baseline. Results are appended to
  `research/experiments.csv` and summarized in `docs/RESEARCH.md`.
- **More data:** extend history to about 3 years (2024-01 onward; Alpaca SIP is free). Broader universe:
  ~100 liquid large/mid caps (price > $10, avg dollar volume high), defined in `research/universe.py`.
- **Experiment config:** strategy params + exit rules + cost model in one dataclass, `daytrader research run <name>`.
- Reuse: `ml/dataset.build_rows`, `ml/features`, `ml/train.walk_forward`, `backtest.simulate_fill`/`backtest_frames`,
  `data/historical.get_bars`, `data/calendar.session_closes`.

## Parallel tracks (subagents in worktrees, after R0 merges)
- **R1. Stops, targets and timeframe (cost/noise):** volatility-scaled stops from a longer horizon
  (5/15-min or daily ATR instead of 1-min); minimum stop so that cost < 0.05R; 5-min bar signals; exits
  (partial at 1R + breakeven, trailing, time stops) evaluated on MFE/MAE paths. Target: cost share < 25% of gross edge.
- **R2. Entry filters with priors (not data mining):** VWAP reversion: skip trend days (stretch cap,
  rel-volume cap, SPY trend, big-gap days); range-day detection (day range vs average daily range).
  ORB: re-test against the clean baseline; test SPY alignment; test fading failed breakouts; drop it if nothing works.
- **R3. New complementary strategy:** trend pullback to VWAP / EMA on in-play stocks (trades the trend
  days that reversion loses on), plus a gap-and-go / gap-fill variant using the daily in-play selection.
- **R4. ML fixes:** train on net-of-cost realized R; target R > 0 (or Huber regression on R); isotonic
  calibration on OOS; score = calibrated expected R from the model, not p·RR; regime features (trend-day
  score, range exhaustion vs ADR, distance to prior-day high/low, SPY volatility); per-strategy models;
  multiple seeds, fold-stability of feature importance.
- **R5 (after R1-R4). Portfolio:** when slots are limited, rank simultaneous setups by score (today it's
  first-come); cap correlated exposure (the same sector/direction); daily in-play selector for the live watchlist.

## Success criteria (dev walk-forward, before touching the locked test)
- Net-of-cost avg R >= +0.10 with the 95% CI excluding 0, over >= 300 trades
- Positive in >= 2/3 of months and in both half-years; beats the clean random baseline
- Then: ONE look at the locked test set. If it holds, run the live engine in paper mode for 4+ weeks
  (forward test) before trusting it. A legitimate outcome is "no edge in this strategy family"; then we
  report it and pivot strategies rather than overfit.

## Verification
- Unit tests for net-of-cost labels (match `simulate_fill` exactly), the clean baseline (never samples
  before the signal), the bootstrap CI, and the universe filter.
- Re-running the y2026 dataset through the new harness reproduces the diagnosis numbers above (sanity).
- Each track's PR includes its standard report vs the R0 baseline; CI green; I review before merging.

## How to run an experiment

```bash
cd backend
uv run daytrader research list                 # registered experiments
uv run daytrader research run baseline         # build (cached) + net-of-cost report on the DEV period
```

1. **Register** an experiment in `daytrader/research/experiments.py` with `register(Experiment(...))`:
   strategies (with params), cost model, dates, universe. Keep old ones so results stay reproducible.
2. **Pre-register the hypothesis** in the log below *before* running it ("stretch cap at 6 ATR should
   cut trend-day losses"). Hypotheses written after seeing results don't count.
3. **Run** it. Each run appends a row to `docs/experiments.csv` (git sha, net R with CI, edge vs baseline,
   months positive). Every run is logged, including the failures, so we know how many things were tried.
4. **Never pass `--final`** (the locked holdout, 2026-10-01 onward) except for a candidate that already
   meets the success criteria on dev. That look happens once.

What the report means:
- **net R**: per trade, after entering at the next bar's open and paying costs (`daytrader/costs.py`:
  max(2 bps, 10% of 1-min ATR) per side; target exits pay none). R is in planned risk per share.
- **[lo, hi]**: 95% confidence interval from a bootstrap that resamples whole trading days.
  If it includes 0, the result is not distinguishable from luck.
- **edge vs baseline**: net R minus the clean random-entry baseline (same side, stop %, RR; entries only at
  or after the signal, same day). Positive means the entry timing carries information.

Data: 109 liquid symbols (`research_universe.json`, built by `daytrader research universe`), split-adjusted
SIP minute bars from 2023-11 cached by `daytrader research backfill`. Caveat: survivorship bias (the list
is today's liquid names).

## Experiment log

| date | experiment | trades | net avg R (95% CI) | vs baseline | notes |
|---|---|---|---|---|---|
| 2026-12-21 | baseline: ORB + VWAP, 25 mega-caps, 12 mo | 5,113 | -0.029 (±0.043), before costs | VWAP -0.03 vs random -0.47 | costs 0.06-0.14R/trade not yet included |
| 2026-12-21 | baseline-megacap-y2026 (R0 harness, dev to 2026-09-30) | 3,946 | -0.143 [-0.194, -0.094] | -0.070 [-0.135, -0.009] | gross -0.013, cost 0.130; 0/10 months positive |
| 2026-12-21 | **baseline** (109 symbols, 2024-01..2026-09) | 62,256 | **-0.140 [-0.159, -0.120]** | -0.021 [-0.042, -0.001] | gross -0.016, cost 0.124; orb -0.038 [-0.079, +0.003], vwap -0.152; 0/33 months positive |
| 2026-12-21 | R4 net-R scorer (#50) | test period | top 10%: +0.017 [-0.063, +0.107] | selected - all +0.166 [+0.075, +0.258] | lift = ORB-over-VWAP choice; no within-strategy skill |
| 2026-12-21 | R3 trend pullback (#51, 109 symbols) | 11,365 | -0.033 [-0.066, +0.003] | +0.017 [-0.019, +0.054] | gross ~+0.03, cost 0.065; corr with VWAP daily -0.34; gaps: no edge |
| 2026-12-21 | top-k per day (portfolio, model test 2026-03-16..09-30) | 132-690 | best live rule: threshold + first 3/day +0.037 [-0.078, +0.159] | every setup -0.114 [-0.171, -0.055] | `research topk`; ranking within a day adds ~nothing (hindsight top-k no better); k=3 beats k=1 and k=5 by noise |
| 2026-12-21 | r6-orb-hold-close (R6 H1: ORB, no target, exit 3:55pm) | 6,750 | -0.040 [-0.092, +0.010] | +0.020 [-0.025, +0.065] | gross +0.025, cost 0.065 (259% of gross); 8/33 months; same as 2R-target ORB |
| 2026-12-21 | r6-rsi2-long (R6 H2: daily RSI(2)<10 > SMA200, next open) | 2,307 | +0.057 [+0.018, +0.094] | +0.046 [+0.011, +0.082] | gross +0.073, cost 0.015 (21%); 24/33 months; 2025H1 -0.027; 3.4 days held |
| 2026-12-21 | r6-rsi2-short (R6 H3: mirror short) | 1,236 | -0.047 [-0.088, -0.002] | -0.023 [-0.065, +0.015] | 12/33 months |
| 2026-12-21 | r6-breakout-long (R6 H4: 20d closing high, 2ATR stop, 3ATR trail) | 1,714 | +0.272 [+0.134, +0.407] | -0.021 [-0.135, +0.091] | random entries earn +0.294: long drift / survivorship, no timing edge; 18/33 months |
| 2026-12-21 | r6-breakout-short (R6 H5: mirror short) | 1,508 | -0.251 [-0.341, -0.153] | -0.032 [-0.110, +0.043] | 8/33 months |
| 2026-12-21 | r6-rsi2moc-long (R6 H6: H2 decided 15:50, market-on-close entry) | 2,210 | **+0.072 [+0.031, +0.109]** | +0.041 [-0.002, +0.083] | gross +0.087, cost 0.016 (18%); 23/33 months; 2025H1 -0.025; best R6 result, below +0.10 |
| 2026-12-21 | r6-rsi2moc2-long (R6 H7: MOC entry and MOC exit) | 2,220 | +0.060 [+0.026, +0.095] | +0.039 [+0.003, +0.074] | 25/33 months; 2025H1 -0.004 |
| 2026-12-21 | R2 H0 control (36 symbols): VWAP / ORB | 21,092 (both) | -0.150 [-0.177, -0.120] / -0.021 [-0.082, +0.039] | -0.021 / +0.049 [-0.009, +0.107] | fast subset, 1 baseline draw |
| 2026-12-21 | R2 H1-H5 VWAP trend-day filters (stretch, rel-vol, SPY trend, gap, range) | 7,583-17,844 | -0.126 to -0.149 | -0.015 to -0.040 | no single filter lifts gross above ~0 |
| 2026-12-21 | R2 H6 VWAP confirmation entry | 15,771 | -0.138 [-0.170, -0.109] | -0.023 [-0.059, +0.009] | waiting for the turn doesn't fix early entries |
| 2026-12-21 | R2 H7 all 5 trend-day filters (36 sym) -> C1 full 109 | 3,600 -> 11,072 | -0.127 -> -0.142 [-0.175, -0.109] | +0.025 -> -0.020 [-0.055, +0.015] | fast-subset edge did not replicate |
| 2026-12-21 | R2 H8 ORB + SPY alignment (36 sym) -> C2 full 109 | 1,699 -> 4,925 | -0.011 -> -0.032 [-0.084, +0.027] | +0.030 -> +0.014 [-0.034, +0.065] | SPY alignment adds nothing |
| 2026-12-21 | R2 H9 failed-breakout fade | 14,749 | -0.118 [-0.140, -0.096] | -0.020 [-0.049, +0.008] | loses |
| 2026-12-21 | R7 H0: every grid candidate (30-min slots, both sides, 109 symbols) | 1,484,820 | -0.048 [-0.049, -0.047] | n/a | sanity: gross +0.001, cost 0.049 (net = minus cost) |
| 2026-12-21 | R7 (a) net-R model finds setups, score >= threshold | 0 | n/a | n/a | OOS threshold (top 0.5%) never reached in test; "expected R > 0" gives 789 trades at -0.065 [-0.51, +0.36]; test AUC 0.491 |
| 2026-12-21 | R7 (b) cross-sectional: long top 3 / short bottom 3 per slot | 8,280 | -0.040 [-0.061, -0.017] | +0.008 [-0.013, +0.029] | model test period; rank IC +0.001; 0/7 months; flat by score decile |
| 2026-12-21 | R7 (c) = (a) + first 3 per day | 0 | n/a | n/a | same as (a) |
| 2026-12-22 | R1 r1-ref (36 symbols, today's stops, 1 baseline draw) | 21,092 | -0.136 [-0.161, -0.109] | -0.013 [-0.044, +0.018] | gross -0.011, cost 0.125; reference for the R1 fast-set runs |
| 2026-12-22 | R1 H1 r1-floor (stop wide enough that cost <= 0.05R) | 21,092 | -0.048 [-0.066, -0.032] | -0.011 [-0.027, +0.005] | gross -0.006, cost 0.042; 5/33 months |
| 2026-12-22 | R1 H2 r1-adr (stop >= 0.4 x avg daily range, + floor) | 21,092 | -0.040 [-0.055, -0.025] | -0.008 [-0.021, +0.005] | gross -0.006, cost 0.034 |
| 2026-12-22 | R1 H3 r1-atr15 (stop >= 3 x 15-min ATR, + floor) | 21,092 | -0.032 [-0.044, -0.021] | -0.007 [-0.018, +0.003] | gross -0.005, cost 0.027; widest stops (median 1.4%) |
| 2026-12-22 | R1 H4 r1-tf5 (signals on 5-min bars) | 6,799 | -0.084 [-0.122, -0.043] | -0.009 [-0.047, +0.031] | gross +0.004, cost 0.088; 9/33 months (row logged twice, same numbers: a re-summary, not a second try) |
| 2026-12-22 | R1 H5 r1-tf5-floor (5-min signals + cost floor) | 6,799 | -0.050 [-0.079, -0.019] | -0.022 [-0.049, +0.004] | gross -0.004, cost 0.046 |
| 2026-12-22 | R1 H6 r1-floor-partial (half off at +1R, then breakeven) | 21,092 | -0.047 [-0.063, -0.032] | -0.010 [-0.026, +0.004] | same as H1: exits change nothing |
| 2026-12-22 | R1 H7 r1-floor-trail (trail by 1R once +1R) | 21,092 | -0.049 [-0.065, -0.033] | -0.011 [-0.026, +0.005] | same as H1 |
| 2026-12-22 | R1 H8 r1-floor-stale (exit at bar 30 unless +0.5R) | 21,092 | -0.051 [-0.064, -0.037] | -0.009 [-0.022, +0.004] | 1/33 months |
| 2026-12-22 | R1 r1-adr-full (H2 confirmation, 109 symbols, 3 draws) | 62,260 | -0.043 [-0.055, -0.030] | -0.013 [-0.023, -0.003] | gross -0.010, cost 0.033; 4/33 months; held, but still negative |

### R1 summary (stops, exits, timeframe, issue #42)
- **Wider stops look better in R only because of how R is measured.** In basis points of position value,
  every variant makes about -1 to 0 bps before costs, pays 3.6-4.2 bps in costs and nets -4 to -6 bps a
  trade (baseline: -0.73 gross, 3.89 cost; r1-adr-full: -1.31 gross, 3.76 cost). With fixed-risk sizing a
  wider stop just means a smaller position. Compare future variants in bps or same-dollar P&L, not net R.
- **Exits are not a lever:** partial profit, trailing stop and stale-trade exits all match the plain floor.
- **ORB on 5-min bars** has the only positive gross (about +3-4 bps against about 4.7 bps cost): break-even
  at best.
- Verdict: no variant meets the success criteria. The edge has to come from entries or selection, and
  R2, R3, R4 and R7 found none intraday. Kept as plumbing: `exits.py` (exit policies), `OnTimeframe`,
  `WiderStops`, `data/resample.py`. The holdout was not touched.

### R7 summary (ML setup discovery, issue #55)
- **No edge.** A model scanning a candidate grid does no better than one grading rule setups: walk-forward
  AUC 0.485, test AUC 0.491, net R flat across score deciles. Cross-sectional ranking (the most plausible
  place for skill) has rank IC ~0; its gross edge (+0.009R) is about a fifth of costs.
- The model's stable top features are all market-level (SPY volatility, range used, VWAP distance, RSI,
  time of day): it learned when the whole market moves, not which stock to pick.
- Cost floor: keeping cost < 0.05R needs stops >= 0.8% of price, so ~93% of these 60-minute trades end at
  the time limit. Same cost wall as every intraday track. Stopped after round 1 (no lead to pre-register).

### R2 summary (entry filters, issue #43)
- **No filter works.** No trend-day filter or confirmation entry lifts VWAP reversion's gross above about 0R;
  costs (~0.13R per trade, 74% of setups at the 0.25% stop floor) are essentially the whole loss.
- **ORB:** gross about +0.03 to +0.04R, net about -0.03R; edge vs the clean baseline +0.014 to +0.017R with
  a CI including 0. SPY alignment adds nothing; fading failed breakouts loses. Recommendation: drop ORB as
  an edge source.
- Kept as plumbing: `FilteredStrategy` (filters add checks to the decision trail), a 100x faster VWAP
  prefilter (identical results).

### R6 summary (longer horizon vs costs, issue #52)
- **Costs stop mattering on daily holds:** 0.014-0.020R per trade (5 bps/side flat, 7-21% of gross) vs
  0.065R for ORB held to the close (the stop is still intraday-sized, so cost in R is unchanged).
- **Holding ORB to the close does not help:** -0.040R, the same as the 2R-target ORB.
- **RSI(2) pullback longs carry real information** (edge vs the random-day baseline about +0.04R with the CI
  above 0 in 2 of 3 variants; positive in 23-25 of 33 months) but net is +0.06 to +0.07R, short of the
  +0.10R bar, and 2025H1 is slightly negative in all variants. Market-on-close entry adds about +0.015R.
- **Breakout longs make +0.27R only because everything long did:** random entry days earn the same.
  Survivorship (today's liquid names) and the 2024-26 bull market inflate any long-hold result.
- Verdict: no strategy meets the success criteria. RSI(2) long + MOC is the only candidate worth more
  work; it was not tuned (one rule set, two execution variants). The holdout was not touched.
