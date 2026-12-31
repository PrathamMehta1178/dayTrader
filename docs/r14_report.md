# R14: can we tell by 10:00 which days QQQ momentum will pay?

**Verdict: no.** Nothing known at 10:00 picked out the days on which R12's QQQ momentum makes money. The frozen score lost money as a
filter and was even with "every signal" as a sizing rule. Neither use passes. Rules, event tables and predictions were committed
before any result (`research/exp_r14.py`, commit 5befc00); the runner and tests followed (2d99036). Nothing was changed after the run.

- **No input survived Holm.** The best was the 14-day average range (busier markets, better momentum): +7.0 bps a day top third
  minus bottom third on 2016-21, p 0.004, Holm p 0.067. Next were the prior VIX close (higher was better) and FOMC days, on which
  momentum lost 7.2 bps a day. There were no survivors, so there is no equal-weight score and only the ridge went to Step C.
- **The inputs predict how big the move is.** Days with a wide or busy first half hour were 19-24 points more likely to have a
  big move after 10:00. A logistic model of that had an AUC of 0.66 on 2016-21, but only 0.55 in 2022-23 and 0.60 in 2024-26.
- **They don't predict whether momentum pays.** The ridge score's rank correlation with the day's result was +0.12 on 2016-21,
  where it was fitted, then -0.04 and -0.05 afterwards.
- **Filter (trade only top-third days):** it beat every signal by $13,628 on 2016-21. Afterwards it was $18,741 behind in 2022-23
  and $14,623 behind in 2024-26. The mean daily lead was -2.8 bps [-5.0, -0.8], so the filter did reliably worse.
- **Sizing (2x / 1x / 0.5x):** +$5,518 in 2022-23, -$1,314 in 2024-26, a mean daily lead of +0.36 bps [-1.47, +2.00]. It is
  behind at 2 bp in 2024-26 and behind in both periods without the 10 best days. Its worst drop was 10.7% against 7.8%.
- **Best days.** The score flagged more of the best days than chance: 60% of the 20 best in 2022-23 and 50% in 2024-26, with
  45% and 36% of all days flagged. But 64-68% of flagged days that traded lost money. The score finds volatile days, which are
  big both ways. 2025-04-09, the best day (+928 bps), was in the middle third.

**Prediction check.**
- Right: the inputs say something about the size of the move (weakly out of sample: AUC 0.55 and 0.60).
- Right: they say nothing reliable about whether momentum pays.
- Right: 2025-04-09 was not flagged, and nothing passes.
- Wrong: there were no Holm survivors (predicted one or two).
- Half right: sizing gave a small gain that misses the interval bar. The filter did worse than predicted: it lost money with an
  interval below zero.

**Caveats.** QQQ momentum itself was chosen in R12 with 2022-26 in view, so these years were unseen for the scores but not for the
strategy. Costs are assumed (1 bp round trip, 2 bp as the check). The first unit session is 2016-02-02 (20 sessions of warm-up), so
2016 differs slightly from R12. The every-signal results match R12's yearly table from 2017 on. The holdout (2026-10-01 onward) was
not requested or loaded. The VIX request ends at 2026-09-30. Breadth coverage was 100% in every year, so no input was dropped.
No event date was left out for lack of a source.

**Configurations tried: 34.** 16 Step A tests, 7 ridge and 5 logistic penalty candidates, then 1 score x 2 uses x 3 runs (1 bp,
2 bp, without the 10 best days). All are logged in `docs/experiments.csv` (46 rows, one per period for Step C).

Rerun with `daytrader research r14 --no-log`. VIX closes from FRED (VIXCLS, to 2026-09-30) are in the cache folder `r14_index`.
FOMC dates are from federalreserve.gov and CPI release dates from the bls.gov archive; both are listed in `exp_r14.py`.

### Step A: each input on 2016-21

Money target = net bps a day of the ten-clock momentum trades at 1 bp. The 95% intervals come from resampling whole months.
"Big move" = the share of days whose move after 10:00 was larger than the 14-day average day.

| Input | Group | Days | Net bps a day [95%] | Big move |
|---|---|---|---|---|
| gap | bottom | 492 | +2.8 [-1.4, +6.7] | 43% |
| gap | middle | 491 | -0.9 [-3.7, +2.2] | 31% |
| gap | top | 491 | +6.3 [+2.4, +10.9] | 32% |
| gap_rel | bottom | 492 | -0.1 [-3.8, +3.7] | 32% |
| gap_rel | middle | 491 | +3.8 [+0.2, +7.5] | 33% |
| gap_rel | top | 491 | +4.6 [+1.2, +8.2] | 42% |
| r30 | bottom | 492 | +5.3 [+1.0, +10.1] | 39% |
| r30 | middle | 491 | +2.1 [-0.5, +5.3] | 32% |
| r30 | top | 491 | +0.8 [-2.8, +4.8] | 36% |
| r30_rel | bottom | 492 | +0.3 [-2.5, +3.0] | 31% |
| r30_rel | middle | 491 | +3.7 [-0.5, +9.0] | 32% |
| r30_rel | top | 491 | +4.2 [-0.4, +9.4] | 44% |
| range_rel | bottom | 492 | +1.5 [-1.0, +4.4] | 24% |
| range_rel | middle | 491 | +3.5 [+0.4, +6.9] | 34% |
| range_rel | top | 491 | +3.3 [-0.7, +7.7] | 48% |
| rvol | bottom | 492 | +1.1 [-1.4, +3.8] | 26% |
| rvol | middle | 491 | +4.3 [+0.3, +8.5] | 36% |
| rvol | top | 491 | +2.9 [-1.1, +7.1] | 45% |
| adr14 | bottom | 492 | -0.5 [-3.3, +2.5] | 40% |
| adr14 | middle | 491 | +2.4 [-0.5, +5.5] | 33% |
| adr14 | top | 491 | +6.4 [+2.8, +10.2] | 33% |
| vix | bottom | 493 | -0.0 [-2.4, +2.6] | 32% |
| vix | middle | 490 | +2.8 [+0.3, +5.7] | 33% |
| vix | top | 491 | +5.5 [+1.9, +9.5] | 42% |
| nr7 | no | 1236 | +3.5 [+1.3, +5.9] | 36% |
| nr7 | yes | 238 | -1.2 [-4.9, +2.8] | 30% |
| fomc | no | 1428 | +3.1 [+1.1, +5.3] | 35% |
| fomc | yes | 46 | -7.2 [-15.1, +0.8] | 39% |
| cpi | no | 1405 | +3.1 [+1.0, +5.5] | 36% |
| cpi | yes | 69 | -4.9 [-12.7, +3.3] | 29% |
| opex | no | 1403 | +2.8 [+0.9, +4.9] | 36% |
| opex | yes | 71 | +2.1 [-5.5, +11.8] | 32% |
| monday | no | 1200 | +2.5 [+0.3, +5.1] | 36% |
| monday | yes | 274 | +3.8 [-0.2, +8.1] | 35% |
| friday | no | 1181 | +2.0 [-0.1, +4.2] | 35% |
| friday | yes | 293 | +5.9 [+1.2, +10.9] | 36% |
| holiday | no | 1360 | +2.5 [+0.6, +4.7] | 35% |
| holiday | yes | 114 | +5.1 [-6.3, +21.8] | 39% |
| breadth | bottom | 492 | +3.3 [-0.6, +7.5] | 35% |
| breadth | middle | 496 | +3.1 [-0.3, +6.7] | 32% |
| breadth | top | 486 | +1.9 [-1.6, +5.5] | 40% |

| Input | Top minus bottom (yes minus no), net bps a day [95%] | p | Holm p | Survives | Big move, top minus bottom |
|---|---|---|---|---|---|
| adr14 | +7.0 [+2.3, +11.9] | 0.004 | 0.067 | no | -7% |
| vix | +5.6 [+1.4, +10.2] | 0.017 | 0.251 | no | +10% |
| fomc | -10.3 [-18.9, -2.1] | 0.017 | 0.251 | no | +4% |
| nr7 | -4.7 [-9.0, -0.3] | 0.038 | 0.499 | no | -6% |
| gap_rel | +4.7 [+0.1, +9.6] | 0.061 | 0.737 | no | +10% |
| cpi | -8.0 [-17.0, +0.4] | 0.075 | 0.830 | no | -7% |
| friday | +3.9 [-1.2, +9.1] | 0.142 | 1.000 | no | +1% |
| r30 | -4.5 [-11.0, +1.9] | 0.189 | 1.000 | no | -2% |
| r30_rel | +4.0 [-2.1, +10.5] | 0.212 | 1.000 | no | +13% |
| gap | +3.5 [-2.3, +10.4] | 0.275 | 1.000 | no | -11% |
| rvol | +1.8 [-2.8, +6.6] | 0.437 | 1.000 | no | +19% |
| range_rel | +1.8 [-3.0, +7.2] | 0.487 | 1.000 | no | +24% |
| breadth | -1.4 [-6.5, +3.7] | 0.585 | 1.000 | no | +4% |
| monday | +1.3 [-3.8, +6.5] | 0.624 | 1.000 | no | -1% |
| holiday | +2.6 [-9.7, +20.1] | 0.738 | 1.000 | no | +3% |
| opex | -0.7 [-8.4, +9.0] | 0.872 | 1.000 | no | -3% |

Weekday (reported, not tested):

| Day | Days | Net bps a day [95%] | Big move |
|---|---|---|---|
| Mon | 274 | +3.8 [-0.2, +8.1] | 35% |
| Tue | 304 | +2.8 [-1.4, +7.5] | 34% |
| Wed | 303 | +2.8 [-2.1, +8.4] | 39% |
| Thu | 300 | -1.3 [-5.7, +3.3] | 33% |
| Fri | 293 | +5.9 [+1.2, +10.9] | 36% |

### Step B: scores fitted on 2016-21

Ridge penalty by time-series CV (validation MSE in bps squared; folds 2018, 2019, 2020, 2021). The chosen alpha was 1,000.

| alpha | 0.1 | 1 | 10 | 100 | 1,000 | 10,000 | 100,000 |
|---|---|---|---|---|---|---|---|
| MSE | 1,587.3 | 1,587.0 | 1,583.7 | 1,566.8 | 1,538.4 | 1,538.6 | 1,544.2 |

Logistic model of the big-move target (reported only): C = 0.01, chosen by CV log loss (0.001: 0.6412, 0.01: 0.6271, 0.1: 0.6400,
1: 0.6529, 10: 0.6550). AUC 0.662 / 0.553 / 0.597 in 2016-21 / 2022-23 / 2024-26.

| Input | Ridge coefficient (bps a day per sd) | Logistic coefficient (per sd) |
|---|---|---|
| gap | +1.13 | -0.096 |
| gap_rel | +1.13 | +0.141 |
| r30 | -1.45 | -0.125 |
| r30_rel | +1.11 | +0.050 |
| range_rel | -0.44 | +0.181 |
| rvol | -0.39 | +0.103 |
| adr14 | +1.21 | -0.171 |
| vix | +0.46 | +0.224 |
| nr7 | -0.83 | -0.023 |
| fomc | -0.92 | +0.047 |
| cpi | -0.76 | -0.052 |
| opex | -0.41 | -0.017 |
| monday | +0.46 | -0.016 |
| friday | +0.95 | -0.006 |
| holiday | +0.30 | +0.036 |
| breadth | -0.17 | +0.094 |

There were no Holm survivors, so there is no equal-weight score. Rank correlation of the ridge score with the day's result: +0.122 /
-0.036 / -0.054.

### Step C: the frozen ridge score against every signal

$100,000, the whole account per trade, ten clocks averaged. Dollars over each period at 1 bp round trip; lead = use minus every signal.
Pass checks: (a) ahead in both later periods, (b) the interval of the mean daily lead above zero, (c) (a) at 2 bp, (d) (a) without the
10 best every-signal days of 2022-26, (e) sizing's worst drop no deeper than 1.5x every signal's (not applicable to the filter).

| Use | 2016-21 use / every / lead | 2022-23 use / every / lead | 2024-26 use / every / lead | Mean daily lead 2022-26, bps [95%] | Lead at 2 bp, 2022-23 / 2024-26 | Lead without the 10 best days, 2022-23 / 2024-26 | Worst drop 2022-26, use / every | Checks a b c d e | Pass |
|---|---|---|---|---|---|---|---|---|---|
| filter | +54,123 / +40,496 / +13,628 | +11,092 / +29,833 / -18,741 | -2,026 / +12,597 / -14,623 | -2.82 [-4.97, -0.84] | -16,230 / -11,361 | -13,972 / +1,863 | -6.3% / -7.8% | n n n n - | no |
| sizing | +100,658 / +40,496 / +60,162 | +35,352 / +29,833 / +5,518 | +11,283 / +12,597 / -1,314 | +0.36 [-1.47, +2.00] | +4,105 / -2,716 | -1,559 / -2,598 | -10.7% / -7.8% | n n n n y | no |

### Best days and flagged days

| Period | Top-third days | 20 best days flagged | Flagged trading days that lost |
|---|---|---|---|
| 2016-21 | 491 of 1,474 | 75% | 53% |
| 2022-23 | 222 of 498 | 60% | 64% |
| 2024-26 | 243 of 684 | 50% | 68% |

2025-04-09 was in the middle third (that day's result: +928 bps).

### By year (dollars on $100,000, 1 bp round trip)

| Year | Every signal | Filter | Sizing |
|---|---|---|---|
| 2016 | -542 | +2,026 | +1,644 |
| 2017 | +951 | +2,135 | +5,414 |
| 2018 | +29,264 | +31,230 | +61,133 |
| 2019 | -824 | +3,767 | +4,808 |
| 2020 | +8,664 | +9,202 | +18,975 |
| 2021 | +2,983 | +5,764 | +8,685 |
| 2022 | +18,089 | +4,252 | +18,871 |
| 2023 | +11,744 | +6,840 | +16,480 |
| 2024 | +7,549 | +115 | +5,431 |
| 2025 | +2,173 | -2,694 | +2,606 |
| 2026 | +2,875 | +553 | +3,246 |
