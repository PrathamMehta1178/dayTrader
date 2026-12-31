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
- **Note (2026-12-25):** the first ML model (`20261221-150852`) was trained and tested on data through 2026-12-18, before
  this lock existed. The holdout is not a clean test for ORB, VWAP reversion or that model.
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
| 2026-12-23 | R6b reproductions: r6-rsi2-long / r6-rsi2moc-long / r6-rsi2moc2-long (re-run unchanged) | 2,307 / 2,210 / 2,220 | +0.057 / +0.072 / +0.060 (same as R6) | +0.046 / +0.041 / +0.039 | identical to R6; now also in bps: net +52 / +63 / +53 bps, cost 10 bps |
| 2026-12-23 | R6b T1 main cell vs SPY over the same window (r6-rsi2moc-long) | 2,210 | net +63 bps; SPY same window +40 bps, beta 1.24 | beta-adj excess +10.7 bps [-11, +32] (week CI) = -0.000R | 17/33 months excess positive; most of the return is the market |
| 2026-12-23 | R6b T5 grid rsi<5: open / moc / moc2 | 1,189 / 1,164 / 1,165 | +0.068 / +0.092 / +0.078 | +0.034 / +0.061 / +0.062 | beta-adj excess +20 / +26 / +17 bps, all week CIs include 0 |
| 2026-12-23 | R6b T5 grid rsi<15: open / moc / moc2 | 3,222 / 3,094 / 3,121 | +0.048 / +0.064 / +0.049 | +0.036 / +0.044 / +0.038 | beta-adj excess -5 / -1 / -4 bps |
| 2026-12-23 | R6b T2 r6b-idx-moc / r6b-idx-open (SPY, QQQ, IWM, DIA, dev, 20 draws) | 120 / 128 | +0.210 [+0.085, +0.330] / +0.164 [+0.072, +0.259] | +0.160 [+0.030, +0.285] / +0.132 [+0.048, +0.216] | net +65 / +58 bps but SPY same window +63 / +57: excess vs SPY ~0 |
| 2026-12-23 | R6b T3 r6b-idxhist-rsi5 / 10 / 15 (4 indices, archive 2016-11..2023-12, next open) | 134 / 241 / 342 | +0.013 / +0.007 / +0.024, all CIs include 0 | +0.030 / +0.009 / +0.043, all CIs include 0 | net +15 / +7 / +10 bps (cost 10); rsi10 edge vs random +5.5 bps [-22, +28]; the dev-period index edge does not replicate |
| 2026-12-24 | R9 H2 gap cont/fade, 12 cells (discovery 2016-21, daily bars, 106 names) | 282-6,607 a cell | -0.193 to +0.175; best eligible pick cont/news/4-8% +0.071 [-0.012, +0.160] | edge vs random -51 to +19 bps, no CI above 0 | net -94 to +12.5 bps; no-news continuation loses badly; adj. lo < 0 everywhere |
| 2026-12-24 | R9 H2 pick (cont, 8-K news, gap 4-8%): check 2022-23 / dev | 237 / 405 | +0.144 [+0.000, +0.298] / -0.066 [-0.164, +0.036] | +60 / -6 bps | net +46 / -19 bps; 09:31-entry execution check on dev -0.015R (-7 bps) |
| 2026-12-24 | R9 H4 post-earnings drift, 6 cells (discovery) | 1,211 each | +0.014 to +0.039; pick open entry, 3-day hold +0.039 [+0.007, +0.069] | +41 bps [+11, +71] | net +40 bps, excess vs SPY +23 [+2.5, +43.5]; adj. lo -0.008 |
| 2026-12-24 | R9 H4 pick (open entry, 3 days): check / dev | 586 / 868 | +0.001 [-0.040, +0.045] / +0.018 [-0.013, +0.051] | -5 / +29 bps | net -19 / +19 bps; excess vs SPY -16 / +22, CIs include 0 |
| 2026-12-24 | R9 H1 ORB + cost floor, dev: all 106 names / H1a in play + 8-K / H1b gap + relvol | 6,541 / 168 / 786 | -0.037 [-0.072, -0.000] / -0.076 [-0.205, +0.065] / -0.044 [-0.140, +0.063] | -0.2 / +0.2 / +0.9 bps | gross -0.1 / -3.2 / +2.8 bps vs cost 4.7 / 6.4 / 6.2 |
| 2026-12-24 | R9 H3 top 3 scanner names a day, ORB, first 3 trades (dev) | 623 | -0.068 [-0.139, +0.007] | -5.3 bps | net -9.5 bps; portfolio (max 3/day) -0.065R, -18.8% |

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

### R6b summary (RSI(2) long: real edge or market drift? issue #52)
Pre-registered in `research/exp_r6b.py` (committed before any run); run with `daytrader research r6b`.
Every trade is also measured in bps of position value and against SPY over its exact window (bought
at the same open/close, sold at the same open/close or at the minute of an intraday stop touch),
with a causal 250-day beta. CIs below are bootstrapped by calendar week (overlapping multi-day
holds make the per-day bootstrap too narrow).

| test | trades | net R [CI] | gross / cost / net bps | SPY same window | beta-adj excess bps [CI] | excess R | edge vs random-day bps | months + (net / excess) | half-years + (net / excess) |
|---|---|---|---|---|---|---|---|---|---|
| T1 main cell r6-rsi2moc-long | 2,210 | +0.072 [+0.031, +0.109] | +73 / 10 / +63 | +40 (beta 1.24) | +10.7 [-11.2, +31.9] | -0.000 [-0.027, +0.025] | +34.5 [-4.1, +70.4] | 23/33 / 17/33 | 5/6 / 4/6 |
| T2 4 indices, dev, H6 (MOC) | 120 | +0.210 [+0.085, +0.330] | +75 / 10 / +65 | +63 (beta 1.05) | -3.9 [-20.6, +12.9] | -0.016 | +46.5 [+5.4, +85.2] | 25/30 / 17/30 | 6/6 / 3/6 |
| T3 4 indices, 2016-11..2023-12, rsi<10 (next open) | 241 | +0.007 [-0.090, +0.106] | +17 / 10 / +7 | +16 (beta 1.06) | -8.3 [-22.8, +4.1] | -0.036 | +5.5 [-22.3, +27.8] | 37/60 / 26/60 | 8/15 / 6/15 |
| T4 S1: weakest third at 2023-12-29 (trailing 12m) | 676 | +0.012 [-0.032, +0.056] | +17 / 10 / +7 | +29 (beta 0.61) | -12.0 [-44.1, +21.8] | -0.018 | +6.9 | 19/33 / 18/33 | 4/6 / 2/6 |
| T4 S1: strongest third at 2023-12-29 | 728 | +0.128 [+0.067, +0.190] | +145 / 10 / +135 | +44 (beta 1.91) | +52.8 [+2.8, +105.3] | +0.043 | +61.7 | 26/33 / 23/33 | 5/6 / 5/6 |
| T4 S2: smallest third by 2023 dollar volume | 678 | +0.083 [+0.035, +0.135] | +91 / 10 / +80 | +38 (beta 1.51) | +24.5 [-18.9, +67.8] | +0.021 | +38.6 | 22/33 / 19/33 | 6/6 / 5/6 |
| T4 S3 (look-ahead): worst third of 2024-26 performers | 522 | -0.040 [-0.094, +0.015] | -12 / 10 / -22 | +35 | -57.6 [-96.5, -17.1] | -0.089 | -17.4 | 16/33 / 13/33 | 2/6 / 1/6 |
| T4 S3 (look-ahead): best third of 2024-26 performers | 870 | +0.146 [+0.091, +0.200] | +141 / 10 / +131 | +42 | +63.0 [+25.3, +101.9] | +0.066 | +66.9 | 27/33 / 25/33 | 5/6 / 5/6 |

T5 grid (109 names, dev; beta-adjusted excess bps, week CI; none picked):

| RSI(2) < | next-open entry & exit | MOC entry, next-open exit | MOC entry & exit |
|---|---|---|---|
| 5 | +0.068R; +19.9 [-14.0, +51.1] | +0.092R; +25.8 [-9.0, +59.8] | +0.078R; +17.2 [-10.7, +46.7] |
| 10 | +0.057R; +7.4 [-13.1, +29.5] | +0.072R; +10.7 [-11.2, +31.9] | +0.060R; +8.0 [-12.0, +27.4] |
| 15 | +0.048R; -5.1 [-26.7, +16.0] | +0.064R; -1.2 [-21.6, +18.1] | +0.049R; -3.8 [-21.1, +14.9] |

- **Verdict: drift** (by the pre-registered rules). After subtracting SPY over the same window, the
  main cell keeps +11 bps a trade (CI -11 to +32), which is 0.000R under equal-risk sizing. All 9
  grid cells are net positive and smooth (no knife-edge), but none has excess vs SPY with a CI above 0,
  and the three rsi<15 cells are negative.
- **The dev-period "edge vs random days" is a market-level bounce, not stock selection.** On the four
  indices (no survivorship) the rule beat random days by +47 bps in 2024-26, but it matched SPY over
  the same windows (excess ~0) and it did **not** replicate in 2016-2023: +7 bps net a trade (gross
  +17, cost 10), +5.5 bps vs random days (CI -22 to +28), 37/60 months. Buying index dips paid in the
  V-shaped 2024-26 market and roughly nothing in the 7 years before.
- **Survivorship inflates the stock result:** names that were weakest at the start of the period
  (a survivorship-free universe would hold more of them) net +7 bps (0.012R) with negative excess;
  the whole result sits in the period's winners (look-ahead diagnostic S3: -22 bps net in the worst
  third, +131 bps in the best). Size (2023 dollar volume) does not explain it.
- Prediction check: T1 came in as predicted (+5..+20 bps, CI including 0); T3 came in below the
  prediction (+7 vs +15..+40 bps); T5 trade counts and the deeper-pullback ordering were as predicted.
- Not done: short side / market-neutral long-short (R6 H3 short lost), pre-2024 single stocks (the
  survivorship bias would be worse there with free data). The holdout was not touched; RSI(2) long
  does not justify the one-time look. R6b kept as plumbing: bps columns and exit kinds on daily
  rows, `research/r6b.py` (same-window market adjustment, week-clustered CIs), the pre-dev daily
  archive (`data.daily.get_daily_bars_archive`, 2016..2023-12-29).

### R8 pre-registration (full S&P 500, 2016-2026 minute data, per-sector models, issue #72)
Committed before any R8 dataset was built; the full text, with predictions, is in
`backend/daytrader/research/exp_r8.py`. Summary:
- **Universe:** point-in-time S&P 500 (`research/universe_sp500.py`, `backend/research_sp500_history.csv`
  from public constituents history; ~505 members a day). A setup counts only on days its stock was a member.
- **Periods:** discovery 2016-01-04..2021-12-31 (design, tuning, training), check 2022-01-03..2023-12-29
  (one frozen look), confirmation = the dev period 2024-01-02..2026-09-30 (only for configs that pass
  check), holdout never loaded.
- **H1** ORB and VWAP reversion with the R1 cost-floor stops, by year, sector, SPY trend and SPY vol tercile.
- **H2** net-R LightGBM trained on discovery, scored on check: pooled / per sector / pooled + sector one-hot.
- **H3** H2 pooled + causal per-stock behaviour features (trailing 120-session ORB follow-through,
  median range, beta, gap-fill rate; trailing own-setup net R). Skill = AUC gain >= 0.01 with CI > 0.
- **H4** per-sector ORB grid (OR 5/15/30 x rel-vol 1.2/1.5/2.0 x 1.5R/2R/3R = 27 cells x 11 sectors),
  best cell per sector frozen on discovery, pooled book tested on check.
- **Bar:** the usual success criteria on check (net >= +0.10R, CI > 0, >= 300 trades, 2/3 months,
  3 of 4 half-years, net bps > 0) **and** a Bonferroni lower bound > 0 over N = 351 pre-counted looks
  (z = 3.80). Prediction: nothing passes.

| date | experiment | trades | net avg R (95% CI) | vs baseline | notes |
|---|---|---|---|---|---|
| 2026-12-24 | R8 H1 ORB + cost floor, point-in-time S&P 500, discovery 2016-21 / check 2022-23 | 105,008 / 35,131 | -0.054 [-0.069, -0.041] / -0.046 [-0.079, -0.014] | -0.007 / -0.013 | bps -1.4/3.9/-5.3 and -0.1/4.0/-4.1; 10/72 and 4/24 months |
| 2026-12-24 | R8 H1 VWAP + cost floor, same | 538,110 / 197,693 | -0.046 [-0.054, -0.038] / -0.049 [-0.067, -0.031] | +0.000 / +0.003 | bps -0.1/3.4/-3.5 and -0.8/3.2/-4.0; 5/72 and 2/24 months |
| 2026-12-24 | R8 H2a/b/c net-R LightGBM (pooled / per sector / + sector one-hot), trained 2016-21, check 2022-23 | 3,469 / 6,250 / 3,008 selected | -0.117 / -0.047 / -0.141, all CIs include 0 | | check AUC 0.530 / 0.527 / 0.530, rank IC +0.037; net R flat across deciles |
| 2026-12-24 | R8 H3 H2a + per-stock behaviour features | 3,184 selected | -0.136 [-0.295, +0.029] | | AUC gain -0.0002 [-0.0008, +0.0006]: no added skill |
| 2026-12-24 | R8 H4 per-sector ORB grid (297 cells), frozen book on check | 54,634 | -0.043 [-0.066, -0.020] | | every sector's best discovery cell was already negative (-0.022 to -0.045R) |

### R8 summary (full S&P 500, 2016-2026 minute data, per-sector models, issue #72)
Pre-registered in `research/exp_r8.py` (committed before any dataset was built); full tables in
`docs/r8_report.md`. Universe: point-in-time S&P 500 (814 membership intervals, ~505 names a day),
a setup counts only on days its stock was a member. Data: 393M split-adjusted SIP minute bars,
2016-01-04..2023-12-29, in a new symbol-year archive (7.5 GB); bars exist for 4,244 of 4,246
member-years (missing: BCR 2018 for 1 day, SCG 2019) and 97-99.6% of member-days have >= 200
minute bars (the gaps are high-priced thin names such as AZO, MTD, NVR), so survivorship is
essentially gone. 306 configs logged in `docs/experiments.csv`; Bonferroni bar over N = 351 looks (z = 3.80).

| hypothesis (check 2022-23 unless noted) | trades | net R [95% CI] | Bonferroni lower | bps gross / cost / net | months + | half-years + | skill | configs |
|---|---|---|---|---|---|---|---|---|
| H1 ORB (discovery 2016-21) | 105,008 | -0.054 [-0.069, -0.041] | -0.081 | -1.4 / 3.9 / -5.3 | 10/72 | 0/12 | edge vs random -0.007 | 1 |
| H1 ORB | 35,131 | -0.046 [-0.079, -0.014] | -0.110 | -0.1 / 4.0 / -4.1 | 4/24 | 0/4 | edge -0.013 [-0.041, +0.016] | 1 (+18 subgroups) |
| H1 VWAP (discovery) | 538,110 | -0.046 [-0.054, -0.038] | -0.062 | -0.1 / 3.4 / -3.5 | 5/72 | 0/12 | edge +0.000 | 1 |
| H1 VWAP | 197,693 | -0.049 [-0.067, -0.031] | -0.084 | -0.8 / 3.2 / -4.0 | 2/24 | 0/4 | edge +0.003 [-0.013, +0.019] | 1 (+18 subgroups) |
| H2a pooled model, selected | 3,469 | -0.117 [-0.277, +0.049] | -0.434 | -5.8 / 3.0 / -8.8 | 9/22 | 1/4 | AUC 0.530, IC +0.037 | 1 |
| H2b per-sector models, selected | 6,250 | -0.047 [-0.114, +0.010] | -0.168 | +0.1 / 3.2 / -3.1 | 11/24 | 1/4 | AUC 0.527, IC +0.035 | 1 |
| H2c pooled + sector one-hot, selected | 3,008 | -0.141 [-0.330, +0.040] | -0.493 | -8.0 / 3.0 / -10.9 | 8/23 | 1/4 | AUC 0.530, IC +0.037 | 1 |
| H3 pooled + behaviour features, selected | 3,184 | -0.136 [-0.295, +0.029] | -0.462 | -7.1 / 3.0 / -10.0 | 10/20 | 1/4 | AUC 0.530 (gain -0.0002 [-0.0008, +0.0006]) | 1 |
| H4 per-sector ORB grid, frozen book | 54,634 | -0.043 [-0.066, -0.020] | -0.087 | -0.5 / 3.6 / -4.1 | 2/24 | 0/4 | | 297 cells + 1 |

- **Verdict: no edge.** Nothing passes the pre-registered check rule, so nothing went to confirmation
  (the dev period was not used for R8 results) and the holdout was not touched.
- **More data and the full S&P 500 changed nothing.** ORB and VWAP lose the same -0.04 to -0.05R a trade
  (-4 to -5 bps) over 8 years and ~880k setups as they did on 109 names in 2024-26: gross is about 0
  bps in every year, sector and regime, and costs (3-4 bps) are the loss. No year was positive.
- **Sectors are noise.** Every sector is negative for both strategies on discovery. The one positive
  check cell (ORB in Utilities, +0.022R, CI -0.050..+0.097) was -0.040R on discovery; it is the
  sign-flipping a null result produces, and nowhere near the Bonferroni bar.
- **Per-sector tuning found nothing to tune.** In all 11 sectors even the best of 27 ORB cells was
  negative on discovery (-0.022 to -0.045R); the frozen picks favour short 5-minute ranges and 1.5R
  targets (smaller losses, not gains) and lose -0.043R on check.
- **Models rank wins, not money.** All four models reach check AUC ~0.53 (rank IC +0.037), better than
  R4/R7, but net R is flat across score deciles: they predict which trades win slightly more often,
  not which earn more after costs. Per-sector models and sector features add nothing; the per-stock
  behaviour features (own ORB follow-through, range, beta, gap fill, own past net R) add exactly zero
  out-of-sample AUC. The discovery-picked threshold (top 10%) selects only ~1.5% of check setups and
  those lose more.
- Prediction check: H1, H2, H3 and the H4 check result came in as predicted. Wrong: H4 discovery winners
  were not even positive in discovery (predicted positive from selection bias), and H1 ORB on
  discovery was slightly worse than predicted (-0.054 vs -0.02..-0.05).
- Kept as plumbing: point-in-time S&P 500 membership + sectors (`research/universe_sp500.py`), the
  2016-2023 minute archive and a resumable rate-limited bulk downloader (`data/historical.py`,
  `research sp500-download`), the full S&P 500 in the dev cache, `FastLabeler` (identical to the
  reference labels, ~50x faster), causal behaviour features. Next: the industry-style round
  (cross-sectional residual signals on a fixed clock, intraday and multi-day) can reuse all of it.

### R9 pre-registration (stocks in play, issue #73; written 2026-12-24 before any R9 run)
Full text, grid and rules: `backend/daytrader/research/exp_r9.py`. Run with `daytrader research r9 all`.
- **Periods:** discovery 2016-01-04..2021-12-31 (the only place anything is chosen), check
  2022-01-03..2023-12-29 and confirmation (dev) 2024-01-02..2026-09-30 with frozen picks. Holdout untouched.
- **Data calls:** Alpaca's free news API returns nothing before 2026-04-29 (one source, fiscal.ai), so
  historical catalysts come from SEC EDGAR 8-K filings with exact acceptance times (`data/edgar.py`):
  "news" = any 8-K in the 18 h before the decision, "earnings" = Item 2.02 since the prior close. Alpaca
  headlines (`data/news.py`) are cached and used for a 2026-04-29..09-30 diagnostic. Universe: the 109
  research names minus SPY/QQQ/IWM (R8's S&P 500 module was not available). Minute bars exist only for dev,
  so H1/H3 run on dev only; H2/H4 use daily bars on all periods.
- **H1** ORB + R1 cost floor on in-play names (|gap| >= 2% AND 8-K news AND first-5-min relvol >= 2; also
  without the news condition) vs all names. **H2** gap continuation vs fade, {news, no news} x {2-4%, 4-8%,
  >= 8%}, open entry, 1 ADR stop, exit at the close (12 cells). **H3** top 3 scanner names a day, ORB, first
  3 trades a day. **H4** post-earnings drift: earnings gap >= 2%, MOC or next-open entry, exit 1-3 closes
  later, vs SPY over the same window (6 cells).
- **Selection/verdict:** H2/H4 pick = highest discovery net bps among cells with >= 300 trades; a lead must
  pass the success bar on discovery, be positive with CI > 0 on check, pass the bar on dev (and beat SPY
  for H4/H2). The bar adds a Bonferroni-adjusted lower bound over all **25** R9 configs. Otherwise: no edge,
  stop.
- **Predictions:** H1 a few hundredths of R better than all-names ORB, below +0.10R; H2 within +-10 bps,
  news leaning continuation, no-news leaning fade; H3 between orb-all and H1; H4 +5..+25 bps net with
  excess vs SPY CI including 0.

### R9 summary (stocks in play, issue #73)
Pre-registered in `research/exp_r9.py` (commit 804ac0a, before any run; earnings-headline rule fixed in
3caa9c4, also before any run). Run with `daytrader research r9 all`. 25 configs counted; the adjusted bar
uses a Bonferroni z of 3.09. Universe: 106 research names (no ETFs). R8's S&P 500 list was not available.

| hypothesis / config | period | trades | net R [95% CI] | adj. lo R | bps gross / cost / net | beta-adj excess vs SPY bps [CI, week] | months + | half-years + |
|---|---|---|---|---|---|---|---|---|
| H2 pick: continuation, 8-K news, gap 4-8% | discovery 2016-21 | 545 | +0.071 [-0.012, +0.160] | -0.064 | +11.3 / 10.0 / +1.3 | -8.8 [-33.9, +14.9] | 40/71 | 9/12 |
| | check 2022-23 | 237 | +0.144 [+0.000, +0.298] | -0.095 | +56.0 / 10.0 / +46.0 | +38.9 [-7.3, +84.5] | 14/24 | 3/4 |
| | dev 2024-26 | 405 | -0.066 [-0.164, +0.036] | -0.224 | -9.0 / 10.0 / -19.0 | -17.1 [-51.0, +19.1] | 12/33 | 2/6 |
| | dev, 09:31 entry (execution check) | 405 | -0.015 [-0.118, +0.087] | -0.176 | +2.9 / 10.0 / -7.1 | -4.6 [-35.3, +27.7] | 14/33 | 4/6 |
| H4 pick: post-earnings drift, next-open entry, 3-day hold | discovery | 1,211 | +0.039 [+0.007, +0.069] | -0.008 | +50.1 / 10.0 / +40.1 | +22.7 [+2.5, +43.5] | 45/72 | 11/12 |
| | check | 586 | +0.001 [-0.040, +0.045] | -0.068 | -8.7 / 10.0 / -18.8 | -16.2 [-59.1, +21.3] | 11/24 | 2/4 |
| | dev | 868 | +0.018 [-0.013, +0.051] | -0.033 | +28.7 / 10.0 / +18.6 | +22.4 [-9.1, +50.2] | 22/33 | 3/6 |
| H1 ORB + R1 floor, all 106 names | dev | 6,541 | -0.037 [-0.072, -0.000] | -0.094 | -0.1 / 4.7 / -4.7 | n/a | 9/33 | 1/6 |
| H1a in play (gap >= 2%, 8-K news, relvol5 >= 2) | dev | 168 | -0.076 [-0.205, +0.065] | -0.296 | -3.2 / 6.4 / -9.6 | n/a | 12/33 | 2/6 |
| H1b in play (gap >= 2%, relvol5 >= 2) | dev | 786 | -0.044 [-0.140, +0.063] | -0.206 | +2.8 / 6.2 / -3.4 | n/a | 11/33 | 3/6 |
| H1c in play with Alpaca news (diagnostic) | 2026-04-29..09-30 | 53 | +0.071 [-0.214, +0.329] | -0.349 | +12.5 / 5.5 / +7.0 | n/a | 4/6 | 2/2 |
| H3 top 3 scanner names, first 3 trades a day | dev | 623 | -0.068 [-0.139, +0.007] | -0.181 | -4.1 / 5.4 / -9.5 | n/a | 13/33 | 1/6 |

- **Verdict: no edge** (pre-registered rules). No config passes the success bar in any period, and no
  adjusted lower bound is above 0. Both discovery picks fail out of sample: the H2 pick barely clears its check
  (CI lower bound +0.0003R, 237 trades) and then loses on dev; the H4 pick is negative on check. The holdout was not touched.
- **H1: being in play does not help ORB.** In-play names make about +3 bps gross a trade more than all names
  (H1b +2.8 vs -0.1), but they also cost more (6.2 vs 4.7 bps: wider 1-minute ranges), so net is the same
  -3 to -5 bps. With a news (8-K) condition only 168 trades are left. The Alpaca-news version (53 trades in
  5 months) is too small to read.
- **H2: no-news gaps do fade, but too little to pay for costs.** Continuation after a gap with no filing loses
  13-84 bps gross (worse the bigger the gap); fading 2-4% no-news gaps makes +8 bps gross against 10 bps of
  costs. Gaps with a filing lean to continuation (+11 to +23 bps gross at 4%+ in 2016-21), which reversed
  in 2024-26. A 1-ADR stop is far inside the range of a gap of 8% or more, so both directions lose there.
- **H4: the post-earnings drift is real but small and unstable.** The gross drift in the gap direction is
  +19 to +50 bps over 1-3 days in 2016-21 and +29 bps in 2024-26, but negative in 2022-23 (bear market),
  and the excess over SPY is about +20 bps with a CI that includes 0 out of sample. That is 0.02-0.04R with
  a 2.5 ATR stop. This matches the literature (the effect has decayed, and it is weakest in mega-caps).
- **Prediction check:** H1 came in as predicted (no gain worth having; H1a a few hundred trades at most);
  H2 mostly as predicted (news leans continuation, no-news leans fade, nothing clears the bar). The exception
  is big no-news gaps, which lose both ways. H3 came in below orb-all (predicted between). H4 matched (+5 to +25
  bps net in 2 of 3 periods, excess CI including 0 out of sample).
- **Data findings:** Alpaca news has no history before 2026-04-29 (20,400 headlines in Apr-Sep 2026, all
  from fiscal.ai). SEC EDGAR 8-Ks are a usable timestamped catalyst source from 2016: 92% of the 161 Item 2.02
  filings in May-Sep 2026 have an Alpaca earnings headline within -6/+30 h, a median of 0.6 h after the
  filing; 98% are filed outside market hours. Earnings-headline rule precision on fresh samples of 50: v1
  66%, v2 80%, v3 84%. ARM, and SHOP before 2025, file 6-Ks, so EDGAR gives them no catalysts.
- **Not done:** 2016-23 minute bars (R8's download) for H1/H3 outside dev, the S&P 500 universe, and
  premarket volume. Given H1's dev result (same net as all names), none of these is likely to change
  the verdict. Kept as plumbing: `data/news.py`, `data/edgar.py`, `research/inplay.py` (the scanner, ready
  to be the live watchlist if a strategy ever needs one), and `research/r9.py`.

### R10 pre-registration (cross-sectional residual signals + daily basket, issue #75; written 2026-12-24 before any R10 result)
Full text, signal list with signs, rules and predictions: `backend/daytrader/research/exp_r10.py`.
- **What changes:** forecast-first instead of setup-first. Every point-in-time S&P 500 member is
  scored at fixed decision times (09:45, 15:30, the close via 15:55 prices) and the target is the
  **residual** return: r - beta x SPY (60 prior sessions) - the leave-one-out sector mean.
  Horizons: i0945 (09:46 -> 15:55), i1530 (15:31 -> 15:55), d1 (close -> next close), d5 (close -> close in 5).
- **Periods:** discovery 2016-01-04..2021-12-31 (all choices), check 2022-01-03..2023-12-29 and
  confirmation 2024-01-02..2026-09-30 frozen. Holdout never loaded; no `--final`.
- **Signals (12, signed, ranked within the day):** rev1d, rev5d, secrev1d (reversal), imom (prior close ->
  10:00, i1530 only), seas (same-window seasonality, intraday only), tow (intraday minus overnight, 20 d),
  mom12_1, indmom (sector 6 m), lowvol (60 d), lowbeta, pead (EDGAR 8-K Item 2.02 reaction, 20 d), abvol.
  43 (signal, horizon) cells.
- **Step A:** daily Spearman IC, Newey-West t (lags = horizon + 5), Holm over 43 cells, one-sided in the
  registered direction; survivors at Holm p < 0.05.
- **Step B:** (a) equal-weight composite of survivors per horizon; (b) ridge on all ranks, walk-forward,
  refit yearly, embargo horizon + 1. (b) kept only if it beats (a) on check IC (one extra look).
- **Step C:** 10 long / 10 short, equal weight, dollar-neutral, <= 3 names per sector per side;
  intraday baskets daily; d1/d5 roll at the close with a hold band chosen on discovery from
  {10, 20, 30}%. Costs: `DEFAULT_COST.slippage_bps(1-min ATR%)` on every entry and exit + 0.5%/yr borrow on
  shorts. 8 basket configs (N for the deflated Sharpe).
- **Pass bar (per final basket):** confirmation net Sharpe >= 1.0 with CI lower bound > 0; net positive in
  check and confirmation; >= 60% months positive; net positive at 2x costs; deflated Sharpe prob > 0.95.
- **Predictions:** 2-6 Holm survivors, mostly reversal at d1/d5 (IC +0.01..+0.03); intraday cells mostly fail;
  indmom ~0 by construction; the d1 basket grosses +3..+10 bps a day against 4-8 bps of costs; intraday
  baskets lose; no basket passes.

| date | experiment | trades | net avg R (95% CI) | vs baseline | notes |
|---|---|---|---|---|---|
| 2026-12-24 | R10 step A, 43 signal x horizon IC cells (discovery 2016-21, ~504 members a day) | ~735k name-days a cell | IC -0.011 to +0.038 (units: IC) | n/a | 13 Holm survivors: rev1d/secrev1d intraday, seas/mom12_1/pead at i1530, lowvol/lowbeta at i0945, d1, d5 |
| 2026-12-24 | R10 step B, (a) composite vs (b) walk-forward ridge, check IC | 4 horizons | (b) +0.025 / +0.026 / +0.013 / +0.007 | (a) +0.016 / +0.022 / +0.007 / +0.002 | (b) kept for all 4 (one extra look at check) |
| 2026-12-24 | R10 step C, 4 frozen baskets (10/10 dollar-neutral), check / confirm, bps a day | 498-689 days | i0945 -12.9 / -9.2; i1530 -5.9 / -6.7; d1 band10 -4.6 / -3.4; d5 band30 -6.3 / -0.7 | Sharpe confirm -1.17 / -4.74 / -0.29 / -0.05 | 8 configs; none passes; DSR <= 0.03 |
| 2026-12-24 | R10 post-hoc: same baskets beta-hedged in SPY (not pre-registered) | same | d1 -5.2 / +7.3; d5 -5.2 / +11.8 bps a day | Sharpe confirm +0.69 / +1.22 [+0.15, +2.29] | check negative for both; intraday still -7 to -15 |

### R10 summary (cross-sectional residual signals + daily basket, issue #75)
Pre-registered in `research/exp_r10.py` (commit e573b2d, before any result). Full tables: `docs/r10_report.md`.
Run with `daytrader research r10-snapshot` then `daytrader research r10`. Data: one snapshot row per
(symbol, session) from the minute archive and the dev cache, 1,478,081 rows, 765 tickers, 2,701 sessions
(2016-01-04..2026-09-30); 503-505 point-in-time members a day, >= 99.8% of member-days with bars (2018: 532
of 533 names). EDGAR Item 2.02 for 592 tickers = 88% of member-days (delisted / renamed names missing).
Three split-adjustment breaks between archive files were back-adjusted (AA 2016-11-01, DD 2017-01-03,
EVHC 2016-12-02). 79 rows in `docs/experiments.csv` (43 IC cells, 8 step B rows, 8 discovery basket
configs, 4 x 2 frozen runs, 12 post-hoc hedge rows).

| final basket (kept score: ridge) | period | gross / cost / net bps a day | Sharpe [95% CI] | months + | turnover | net at 2x costs | deflated Sharpe |
|---|---|---|---|---|---|---|---|
| i0945 (09:46 -> 15:55) | check | -1.9 / 11.0 / -12.9 | -1.59 [-3.05, -0.15] | 8/24 | 100% | -23.9 | |
| | confirm | +2.8 / 11.9 / -9.2 | -1.17 [-2.10, -0.28] | 14/33 | 100% | -21.1 | 0.000 |
| i1530 (15:31 -> 15:55) | check | +2.4 / 8.3 / -5.9 | -5.61 [-7.34, -3.95] | 2/24 | 100% | -14.2 | |
| | confirm | +1.7 / 8.3 / -6.7 | -4.74 [-6.62, -3.01] | 7/33 | 100% | -15.0 | 0.000 |
| d1, band 10% | check | -3.0 / 1.5 / -4.6 | -0.31 [-1.60, +1.00] | 12/24 | 16% | -6.1 | |
| | confirm | -1.4 / 1.9 / -3.4 | -0.29 [-1.14, +0.54] | 20/33 | 21% | -5.3 | 0.013 |
| d5, band 30% | check | -5.9 / 0.4 / -6.3 | -0.43 [-1.69, +0.74] | 13/24 | 2% | -6.7 | |
| | confirm | -0.3 / 0.4 / -0.7 | -0.05 [-0.89, +0.72] | 17/33 | 3% | -1.1 | 0.033 |

- **Verdict: no edge** (pre-registered bar). All four frozen baskets lose money in check and in
  confirmation, and none is positive at 1x costs in either period. Nothing went near the holdout.
- **The signals are real; the trades are not.** 13 of 43 cells survive Holm on 2016-21, and several hold
  out of sample: intraday reversal at 09:45 (IC +0.022 in check and in confirmation, t ~3.7) and
  same-window seasonality at 15:30 (IC +0.023, t 5.5-6.1). The ridge beats the equal-weight composite on
  check in all four horizons (IC +0.007 to +0.026). These are the published effects, and they still exist
  in the S&P 500.
- **Intraday, costs are 2-4x the gross.** The 09:45 basket grosses -2 to +3 bps a day and the 15:30 one
  +2 to +4 bps (24 minutes), against 8-12 bps of costs: 20 legs pay entry and exit every day at the
  2 bps-per-side floor (more at the open). Same cost wall as R1-R9, now for a cross-sectional book.
- **Multi-day, the residual edge is beta in disguise.** At d1/d5 the surviving signals are low volatility
  and low beta. A dollar-neutral 10/10 book of low-beta longs and high-beta shorts has a net beta of
  -1.3 to -1.8, so it loses with the market rising (gross -1 to -10 bps a day) even though it ranks
  residual returns correctly. Costs are small there (0.4-1.9 bps a day; the hold band cuts turnover to
  2-21% a day).
- **Post-hoc only (not pre-registered, cannot pass):** hedging that beta with SPY turns d1/d5 positive
  in 2024-26 (d5: +11.8 bps a day, Sharpe 1.22 [0.15, 2.29]) but they lose about 5 bps a day in check
  2022-23. This is the betting-against-beta anomaly, which is known to fail in some regimes. It is a
  hypothesis for a new pre-registered round (beta-neutral construction), not a result.
- **Prediction check:** wrong on step A (13 survivors vs 2-6 predicted, and the d1/d5 survivors are
  low-vol/low-beta, not reversal; intraday reversal and seasonality did survive). Wrong on step B
  (ridge beat the composite by 0.004-0.008 IC). Wrong on the d1 gross (beta drag made it negative instead
  of +3..+10). Right that the intraday baskets lose to costs and that no basket passes.
- Kept as plumbing: the snapshot builder (`research/panel.py`, one row per symbol-session, holdout
  guard), residual returns, the signal library (`research/signals.py`), the basket backtester with hold
  band, borrow, monthly block-bootstrap Sharpe and deflated Sharpe (`research/portfolio.py`).

### R11 pre-registration (linked stocks, slower holds, market-hedged; written 2026-12-25 before any R11 result)
Full specification, sanity checks and predictions: `backend/daytrader/research/exp_r11.py`.
- **Question:** do stocks that move together signal each other? Correlation today is not a signal. It becomes one
  only if a stock that drifts from its linked peers comes back, or follows them later.
- **Peers:** the 10 S&P 500 members with the highest correlation of market-adjusted returns over the prior 252
  sessions, refreshed monthly, any sector.
- **Signals (8):** peergap5, peergap21, peergap5_nonews (reversal to peers); peerlead1, peerlead5, peermom21
  (following peers); pcagap (15-factor PCA residual, Avellaneda & Lee); rev5d (R10's sector reversal, the control).
  Horizons 5 and 21 sessions: 16 cells, Holm on discovery.
- **Link test:** a surviving peer signal must beat the 95th percentile of 100 random same-sector peer sets.
- **Baskets:** equal-weight composite, beta-neutral score, SPY hedge on the rest, 25 or 50 names a side, hold band
  20% or 40%: 4 configs per horizon, one frozen each. Dividends included. **Pairs:** one classic 2-sigma config.
- **Periods:** discovery 2016-21, check 2022-23, confirmation 2024-01..2026-09 (only if check net > 0). Holdout never
  loaded. Check and confirmation were already seen for related signals, so a pass would be a lead, not proof.
- **Pass bar:** confirmation net Sharpe >= 1.0 with CI > 0; net positive in check and confirmation at 1x and 2x costs;
  >= 60% of months positive in both; deflated Sharpe > 0.95; net beta within 0.1.
- **Predictions:** 2-4 of 16 cells survive, mostly reversal; linked peers add little over sector peers; gross 2-5 bps a
  day against about 2 bps of costs; nothing passes.
- **Amendments (2026-12-25, before any R11 step ran; signals, configs and pass bar unchanged):** (1) the label-shuffle
  check uses the mean of 20 permutations with limit 0.001, because one permutation against 0.002 fails by luck about 12%
  of the time; (2) false one-day jumps from wrongly recorded spin-offs, three wrong dividend/split days and one day of
  bad prints are repaired by a fixed list. At that point only a no-dividend validation run of peergap5 existed.

### R11 summary (linked stocks, slower holds, market-hedged, issue #80)
**Verdict: no edge by the registered bar.** Full tables, checks and diagnostics: `docs/r11_report.md`.
- **Step A: 0 of 16 cells survived**, so the basket track stopped there: no link test, no basket, and no 2022-26 look for
  these signals. Closest: peergap5_nonews d5, IC +0.0114, t 2.39, Holm p 0.134. The 5-day reversal cells are positive
  but too weak; lead-lag and every 21-session cell are indistinguishable from zero.
- **Linked peers did not beat the sector control on size** (peergap5 +0.0099 against rev5d +0.0131 at d5). Step B, the
  proper test of whether links matter, never ran.
- **Pairs: fail, by one month.** Net bps a day +0.68 / +0.55 / +0.54 and Sharpe +0.58 / +0.81 / +1.02 in discovery /
  check / confirmation (confirmation CI [+0.02, +2.11]), positive at 2x costs in all three. Check had 14 of 24 positive
  months (58%, bar 60%). Every other requirement was met. The verdict was already fixed when confirmation was run.
- **Read the pairs result with care.** It is about 1.4% a year on capital, the discovery gain disappears without its best
  5 days, and the confirmation interval only just excludes zero. It is a small lead, not an edge.
- **Prediction check:** wrong on step A (0 survivors against 2-4). Pairs "about 0 after costs" was close: slightly
  positive. Right that nothing passes.
- Kept as plumbing: dividend-adjusted daily bars with a holdout guard (`data/daily.py`), a list of 26 false price breaks
  R10 did not know about, peer and pair formation (`research/links.py`), the gated runner (`research/r11.py`).

### R12 summary (index momentum, strength score, sizing; exploratory, 2026-12-25)
**Verdict: one lead, no proven edge.** Full tables: `docs/r12_report.md`. This round was a free search at the user's request,
so there was no pre-registration. Choices were made on 2016-21 and read on 2022-23 and 2024-26. The holdout was not loaded.
- **Lead: noise-area momentum on QQQ** (Zarattini, Aziz & Barbon 2024, rules unchanged). Net +3.4 / +6.6 / +2.3 bps a trade
  averaged over ten clock offsets, Sharpe +0.98 / +1.78 / +0.54. The 2024-26 t-stat is 0.90. SPY faded and IWM lost.
- **Strength = move since yesterday's close above 1%** (picked on 2016-21): Sharpe +1.12 / +1.90 / +0.69. Strong minus weak
  in 2024-26 is not significant.
- **Overfitting checks:** 2018 made about a third of the total and the best 10 days nearly half. On seven unseen funds it worked
  on XLK and SMH and lost overall on DIA, XLF, XLE, GLD and TLT.
- **Stock filter pairs:** best 50 of 1,974 went from +23.5 bps to -10.1 and -9.3 out of sample. **Strength model:** strongest
  1% net -10.4 / -15.0 / +42.5 bps, so the sign depends on the period.
- **Gates as a stand-in for judgement** (`r12_gates.py`, rules committed first): four walk-forward models, best on 2018-21 kept.
  Approved minus all trades was +12.4 bps there and +0.7 [-5.7, +7.9] on 2022-26. All gates made +$930 on $100,000 in 2022-26,
  against +$6,211 without the model gate. The model skipped all of the ten best days.
- **Next, if wanted:** record QQQ trades in shadow with these exact rules. Do not tune them on these years again.

### R13 summary (hold instead of selling at a loss, 2026-12-26)
**Verdict: no pass.** Rules in `research/exp_r13.py` (committed first), full tables in `docs/r13_report.md`. 21 configurations plus sensitivity runs. Holdout not loaded.
- **Never selling at a loss** won 99% of closed trades and turned $10,000 into $17,478 (dips), $22,540 (breakouts) and $22,014 (random stocks) from
  October 2016 to September 2026. SPY made $41,498. On average 52-64% of the money was stuck in losers.
- It beat selling only through lower turnover: at zero cost, selling did better for dips and random stocks.
- **Survivorship:** using only today's index members would have shown $37,373 for dips instead of $17,478.
- **Best, not a pass:** QQQ above its 200-day average, R12 momentum otherwise: $69,115 against $67,198 for holding QQQ, worst drop 27% against 35%. The lead comes from
  2018 and 2022, the years behind R12's lead.
- Nasdaq-100 since 1986: the never-sell rule won 190 of 190 trades and was stuck for 14.7 years in one of them.

### R14 pre-registration (predict trend days by 10:00, issue #86; written 2026-12-26 before any R14 result)
Full rules, event tables, sources and predictions: `backend/daytrader/research/exp_r14.py`.
- **Question:** using only what is known by 10:00 ET, can we flag the days on which R12's QQQ momentum (ten clocks, 1 bp round
  trip) pays, well enough that trading only flagged days, or sizing up on them, beats taking every signal after costs?
- **Unit:** one row per full QQQ session R12 evaluates. **Money target:** that day's net bps (`r12.daily`). **Plain target**
  (descriptive): |close / price at 10:00 - 1| above the 14-day mean |open-to-close| move.
- **Inputs (16, all causal at 10:00):** gap and |gap| vs its 14-day mean; 09:30-10:00 return and its size vs its 14-day mean;
  first-30-minute range vs its 14-day mean; first-30-minute volume vs its 20-day mean; 14-day mean daily range; prior VIX close;
  NR7; FOMC statement day, CPI day, monthly options expiry; Monday, Friday; next to a holiday or early close; S&P 500 breadth at
  10:00 (dropped if any year's coverage is below 90%).
- **Step A (2016-21):** tercile tables, top minus bottom with a month-bootstrap interval, Holm over the inputs. **Step B:** ridge
  (penalty by time-series CV inside 2016-21) and an equal-weight score of the Holm survivors, frozen. **Step C:** top-third filter
  and 2x / 1x / 0.5x sizing against every signal, judged on 2022-23 and 2024-26.
- **Pass bar (per use and score):** beats every signal in both later periods; month-bootstrap interval of the mean daily gain over
  2022-26 above zero; still beats it at 2 bp and without the 10 best every-signal days; sizing's worst drop no deeper than 1.5x.
- **Caveat:** QQQ momentum was chosen in R12 with 2022-26 in view, so a pass is a lead.
- **Prediction:** the inputs predict how big the day's move is but not whether momentum pays; a small gain that misses the interval
  bar; news shocks such as 2025-04-09 are not flagged. Nothing passes.

### R14 summary (predict trend days by 10:00, issue #86, 2026-12-26)
**Verdict: no pass.** Rules in `research/exp_r14.py` (committed first), full tables in `docs/r14_report.md`. 34 configurations, 46 log rows. Holdout not loaded.
- **Step A: no input survived Holm.** Best: the 14-day average range, +7.0 bps a day top minus bottom third on 2016-21 (Holm p 0.067); then the
  prior VIX close and FOMC days (-7.2 bps a day on them). The equal-weight score therefore does not exist; only the ridge went to Step C.
- **The inputs predict the size of the move, weakly:** a wide or busy first half hour raises the share of big moves after 10:00 by 19-24 points;
  logistic AUC 0.66 on 2016-21, 0.55 and 0.60 afterwards. They do not predict whether momentum pays: the ridge score's rank correlation with
  the day's result is +0.12 where fitted, -0.04 and -0.05 afterwards.
- **Filter (top third only):** $18,741 and $14,623 behind every signal in 2022-23 and 2024-26; mean daily lead -2.8 bps [-5.0, -0.8].
- **Sizing (2x / 1x / 0.5x):** +$5,518 and -$1,314; mean daily lead +0.36 bps [-1.47, +2.00]; worst drop 10.7% against 7.8%.
- The score flags volatile days: 50-60% of the 20 best days were flagged later on, but 64-68% of flagged days that traded lost. 2025-04-09 was
  in the middle third.
- Prediction check: right on move size, on no money signal, on 2025-04-09 and on no pass; wrong on Holm survivors (0, not 1-2); the filter
  did worse than the predicted small gain.

### R15 pre-registration (what our trades really cost; written 2026-12-29 before the download)
Full rules, sample sizes, limits and predictions: `backend/daytrader/research/exp_r15.py`.
- **Question:** what do our trades cost at real bid and ask prices, and does that change any verdict?
- **Cost map:** 40 sessions, 100 S&P 500 members by dollar volume plus QQQ and SPY, eight times of day.
- **Our trades:** 120 random point-in-time tickers; 1,000 trades per strategy and period (ORB, VWAP reversion, RSI(2) dips), and every QQQ momentum trade on one
  clock. Market orders pay the ask or get the bid one second after the decision.
- **A verdict changes only if** net at measured cost has a 95% range above zero in both 2022-23 and 2024-26.
- **Prediction:** QQQ and the largest stocks cost less than assumed, mid-size stocks in the first half hour cost more, ORB and VWAP still lose, no verdict changes.

### R15 summary (what our trades really cost, 2026-12-30)
**Verdict: nothing changes.** Rules in `research/exp_r15.py` (committed first), full tables in `docs/r15_report.md`. 27 configurations, 81 log rows. Holdout not loaded.
- **Measured round-trip cost, 2016-21 / 2022-23 / 2024-26 (bps):** ORB 6.8 / 9.3 / 12.1 (assumed 4.3); VWAP 4.6 / 5.8 / 7.4 (assumed 3.6); QQQ momentum
  1.0 / 1.8 / 1.3 (assumed 1.0); dips just after the open 78 / 70 / 96, at 09:35 19 / 23 / 36 (assumed 10).
- **Net in 2024-26:** ORB -12.3 [-15.3, -9.2]; VWAP -7.6 [-9.2, -6.0]; QQQ momentum +3.9 [-1.1, +8.9]; dips at 09:35 +16.6 [-7.6, +40.7].
- **Time of day matters most:** the middle fifth's average gap falls from 43.7 bps at 09:31 to 4.6 at 15:45. QQQ and SPY stay near 0.5.
- The dips' cost at the open is an upper bound: it prices a market order just after 09:30, not the opening auction.
- Prediction check: right on mid-size stocks, on ORB and VWAP and on no change; wrong on the largest stocks and on QQQ, which did not cost less than assumed.
- `costs.py` is unchanged, so earlier results keep their meaning. Read single-stock results made with it as too kind.
