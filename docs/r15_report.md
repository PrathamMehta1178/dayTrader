# R15: what do our trades really cost?

**Verdict: no result changes.** Real bid and ask prices make single-stock day trading look worse than we assumed, and QQQ about the same.
Rules, sample sizes and predictions were committed before the download (`research/exp_r15.py`, commit a8c1620). Nothing was changed after the run.

One bp is $1 on a $10,000 trade. "Measured cost" is what is lost by buying at the real ask and selling at the real bid one second after each decision,
instead of trading at the bar price.

| Strategy | Assumed cost | Measured, 2016-21 | 2022-23 | 2024-26 | Net after measured costs, 2024-26 [95%] |
|---|---|---|---|---|---|
| Opening range breakout | 4.3 | 6.8 | 9.3 | 12.1 | -12.3 [-15.3, -9.2] |
| VWAP reversion | 3.6 | 4.6 | 5.8 | 7.4 | -7.6 [-9.2, -6.0] |
| RSI(2) dips, order just after the open | 10.0 | 78.1 | 69.7 | 96.0 | -43.7 [-67.5, -19.9] |
| RSI(2) dips, order at 09:35 | 10.0 | 18.9 | 23.3 | 35.8 | +16.6 [-7.6, +40.7] |
| QQQ momentum (one clock) | 1.0 | 1.0 | 1.8 | 1.3 | +3.9 [-1.1, +8.9] |

- **ORB and VWAP reversion** make about nothing before costs, so the cost is the loss. It is 1.3 to 2.8 times what the old model charged.
- **Dips depend on when you trade.** One second after the open the average gap is over 80 bps, which removes the whole gain. Waiting until 09:35 cuts the cost to
  19-36 bps, but the result is then lost in the noise in 2016-21 and 2024-26, and negative in 2022-23.
- **QQQ momentum survives.** Its cost stays near the assumed 1 bp. The recent period is still not clearly above zero, so it stays a lead and not a pass.
- **The opening minutes are expensive.** For the middle fifth of S&P 500 stocks the average gap is 43.7 bps at 09:31, 13.6 at 10:00 and 4.6 at 15:45.
  QQQ and SPY stay near 0.5 bps all day.

**Prediction check.**
- Right: mid-size stocks in the first half hour cost more than assumed; ORB and VWAP still lose; no verdict changes.
- Wrong: the largest stocks also cost more than assumed, not less (the most traded fifth averages 7.7 bps at 10:00).
- Wrong: QQQ did not cost less than assumed. Its gap is about 0.5 bps, but one second of delay adds most of a bp, because the price is already moving our way.

**Caveats.**
- **The dips' cost at the open is an upper bound.** The rules price a market order one second after 09:30. A real order sent before the open would join the opening
  auction and get one price with no gap. We don't have auction fills, so neither dip version replaces R6's figure. R6b had already found that the dips' gain was
  mostly the market rising.
- **Quoted gaps can overstate costs.** Brokers often fill small orders slightly inside the bid and ask. We can't see that in quotes.
- **They can also understate them.** 11-27% of $10,000 stock orders were larger than the size shown at the best price. Market impact is not included. Target exits are free here,
  which is generous.
- Gaps were wider in 2024-26 than in 2016-21 for all five groups of stocks. The map covers 40 days, and we did not test why.
- The sample measures cost, not profit: profit before costs comes from all 188,948 trades of the 120 random tickers and QQQ. The years 2022-26 were seen in earlier rounds.
- The holdout (2026-10-01 onward) was not requested or loaded. The old cost model is unchanged in the code, so earlier results keep their meaning. From here on,
  read single-stock results made with it as too kind.

**Checks.** 80,900 quotes; 0.01% of map lookups were unusable, and at most 0.3% of fills in the main version fell back to the old model. No fill was more than 20% from its bar.
Three runs gave identical tables, and two trades worked out separately matched to six decimals. The latest quote is from 2026-09-30.

**Where the cost comes from** (average bps, main version, trades closed by a market order):

| Strategy | Price move before entry | Half the gap at entry | Price move before exit | Half the gap at exit |
|---|---|---|---|---|
| ORB | -0.7 | 6.5 | -0.5 | 3.7 |
| VWAP reversion | +0.2 | 3.5 | -0.4 | 2.7 |
| Dips | +1.8 | 41.7 | +1.3 | 41.3 |
| QQQ momentum | +0.8 | 0.3 | -0.1 | 0.3 |

**Configurations: 27** (four strategies in two versions, plus the dips at 09:35, over three periods), each at 1x, 1.5x and 2x cost: 81 rows in `docs/experiments.csv`.

Rerun with `daytrader research r15 --no-log` (needs the downloaded quotes; `--fetch` gets them in about 10 hours). Raw quotes stay out of the repository
because Alpaca's data terms are personal use only.

## Full tables

### What a round trip costs at one moment (average bid-ask gap in bps; 1 bp = $1 on $10,000)

| Group | 09:31 | 09:35 | 09:45 | 10:00 | 10:30 | 12:00 | 14:00 | 15:45 |
|---|---|---|---|---|---|---|---|---|
| QQQ and SPY | 0.6 | 0.5 | 0.5 | 0.6 | 0.5 | 0.5 | 0.5 | 0.4 |
| Most traded fifth | 20.0 | 12.2 | 8.6 | 7.7 | 6.2 | 4.8 | 4.2 | 3.2 |
| Second fifth | 36.1 | 23.0 | 15.4 | 12.4 | 9.1 | 6.7 | 6.2 | 4.5 |
| Middle fifth | 43.7 | 28.1 | 18.3 | 13.6 | 9.9 | 7.5 | 6.7 | 4.6 |
| Fourth fifth | 52.1 | 32.8 | 20.6 | 15.5 | 11.5 | 8.3 | 7.4 | 4.9 |
| Least traded fifth | 61.7 | 39.8 | 23.7 | 17.5 | 12.7 | 9.3 | 8.0 | 5.5 |

The same, for the typical (median) stock:

| Group | 09:31 | 09:35 | 09:45 | 10:00 | 10:30 | 12:00 | 14:00 | 15:45 |
|---|---|---|---|---|---|---|---|---|
| QQQ and SPY | 0.5 | 0.5 | 0.5 | 0.5 | 0.4 | 0.4 | 0.4 | 0.4 |
| Most traded fifth | 12.7 | 7.6 | 5.5 | 4.8 | 3.8 | 3.1 | 2.8 | 2.1 |
| Second fifth | 24.6 | 15.7 | 10.8 | 8.3 | 6.2 | 4.5 | 4.1 | 3.0 |
| Middle fifth | 31.7 | 20.3 | 12.8 | 9.4 | 7.0 | 5.4 | 4.9 | 3.4 |
| Fourth fifth | 38.6 | 21.8 | 14.2 | 10.3 | 8.2 | 5.9 | 5.0 | 3.6 |
| Least traded fifth | 47.7 | 26.8 | 16.3 | 12.6 | 9.3 | 6.9 | 6.0 | 4.2 |

Average gap by period and kind of day:

| Group | 2016-21 | 2022-23 | 2024-26 | Calm days | Wide-range days |
|---|---|---|---|---|---|
| QQQ and SPY | 0.5 | 0.5 | 0.5 | 0.5 | 0.7 |
| Most traded fifth | 6.6 | 8.1 | 12.5 | 7.6 | 10.8 |
| Second fifth | 11.1 | 13.2 | 21.8 | 13.3 | 16.7 |
| Middle fifth | 12.7 | 16.2 | 25.3 | 15.7 | 19.2 |
| Fourth fifth | 14.0 | 19.4 | 30.1 | 17.5 | 24.1 |
| Least traded fifth | 17.7 | 20.3 | 33.9 | 21.0 | 26.2 |

Unusable lookups: 0.01% of 32,640.

### Measured cost of our own trades (bps a trade, round trip)

| Strategy | Version | Period | All trades | Priced sample | Before costs | Old cost | Measured cost | Median | Net, old | Net, measured [95%] | At 1.5x | At 2x |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dip | one second later | 2016-21 | 2,913 | 1,000 | +31.6 | 10.0 | 78.1 ± 5.8 | 56.4 | +21.6 | -46.4 [-69.6, -23.2] | -85.5 | -124.5 |
| dip | one second later | 2022-23 | 916 | 916 | -15.0 | 10.0 | 69.7 ± 4.5 | 54.3 | -25.0 | -84.7 [-122.0, -47.3] | -119.5 | -154.4 |
| dip | one second later | 2024-26 | 1,577 | 1,000 | +52.3 | 10.0 | 96.0 ± 5.9 | 76.1 | +42.3 | -43.7 [-67.5, -19.9] | -91.7 | -139.7 |
| orb | one second later | 2016-21 | 16,698 | 1,000 | -1.1 | 4.3 | 6.8 ± 0.6 | 4.5 | -5.4 | -8.0 [-9.8, -6.2] | -11.4 | -14.8 |
| orb | one second later | 2022-23 | 5,868 | 1,000 | -0.3 | 4.3 | 9.3 ± 0.7 | 6.0 | -4.5 | -9.6 [-13.0, -6.2] | -14.2 | -18.9 |
| orb | one second later | 2024-26 | 7,138 | 1,000 | -0.2 | 4.3 | 12.1 ± 0.9 | 8.4 | -4.5 | -12.3 [-15.3, -9.2] | -18.3 | -24.4 |
| qqq_momentum | one second later | 2016-21 | 1,245 | 1,245 | +5.6 | 1.0 | 1.0 ± 0.2 | 0.9 | +4.6 | +4.5 [+1.5, +7.6] | +4.0 | +3.5 |
| qqq_momentum | one second later | 2022-23 | 462 | 462 | +7.8 | 1.0 | 1.8 ± 0.3 | 1.6 | +6.8 | +5.9 [+0.1, +11.8] | +5.0 | +4.1 |
| qqq_momentum | one second later | 2024-26 | 563 | 563 | +5.2 | 1.0 | 1.3 ± 0.3 | 1.0 | +4.2 | +3.9 [-1.1, +8.9] | +3.3 | +2.7 |
| vwap_reversion | one second later | 2016-21 | 83,443 | 1,000 | +0.3 | 3.6 | 4.6 ± 0.4 | 3.3 | -3.3 | -4.3 [-5.2, -3.3] | -6.6 | -8.8 |
| vwap_reversion | one second later | 2022-23 | 31,433 | 1,000 | -0.3 | 3.5 | 5.8 ± 0.4 | 4.0 | -3.8 | -6.1 [-7.6, -4.5] | -9.0 | -11.8 |
| vwap_reversion | one second later | 2024-26 | 36,692 | 1,000 | -0.2 | 3.6 | 7.4 ± 0.6 | 5.2 | -3.8 | -7.6 [-9.2, -6.0] | -11.3 | -15.0 |
| dip | no delay | 2016-21 | 2,913 | 1,000 | +31.6 | 10.0 | 121.6 ± 8.6 | 90.0 | +21.6 | -90.0 [-114.1, -65.9] | -150.8 | -211.6 |
| dip | no delay | 2022-23 | 916 | 916 | -15.0 | 10.0 | 104.9 ± 5.8 | 92.3 | -25.0 | -119.9 [-157.4, -82.3] | -172.3 | -224.8 |
| dip | no delay | 2024-26 | 1,577 | 1,000 | +52.3 | 10.0 | 139.3 ± 9.1 | 107.7 | +42.3 | -87.0 [-111.7, -62.2] | -156.6 | -226.3 |
| orb | no delay | 2016-21 | 16,698 | 1,000 | -1.1 | 4.3 | 6.5 ± 0.6 | 4.3 | -5.4 | -7.7 [-9.5, -5.9] | -11.0 | -14.2 |
| orb | no delay | 2022-23 | 5,868 | 1,000 | -0.3 | 4.3 | 8.6 ± 0.7 | 5.4 | -4.5 | -8.9 [-12.3, -5.5] | -13.2 | -17.5 |
| orb | no delay | 2024-26 | 7,138 | 1,000 | -0.2 | 4.3 | 11.6 ± 0.8 | 7.9 | -4.5 | -11.8 [-14.8, -8.8] | -17.6 | -23.4 |
| qqq_momentum | no delay | 2016-21 | 1,245 | 1,245 | +5.6 | 1.0 | 0.3 ± 0.1 | 0.5 | +4.6 | +5.3 [+2.3, +8.3] | +5.2 | +5.0 |
| qqq_momentum | no delay | 2022-23 | 462 | 462 | +7.8 | 1.0 | 0.3 ± 0.2 | 0.3 | +6.8 | +7.5 [+1.6, +13.3] | +7.3 | +7.2 |
| qqq_momentum | no delay | 2024-26 | 563 | 563 | +5.2 | 1.0 | 0.2 ± 0.2 | 0.3 | +4.2 | +5.0 [+0.0, +10.0] | +4.9 | +4.8 |
| vwap_reversion | no delay | 2016-21 | 83,443 | 1,000 | +0.3 | 3.6 | 4.3 ± 0.4 | 3.2 | -3.3 | -4.0 [-5.0, -3.1] | -6.2 | -8.3 |
| vwap_reversion | no delay | 2022-23 | 31,433 | 1,000 | -0.3 | 3.5 | 5.4 ± 0.4 | 3.8 | -3.8 | -5.7 [-7.3, -4.2] | -8.5 | -11.2 |
| vwap_reversion | no delay | 2024-26 | 36,692 | 1,000 | -0.2 | 3.6 | 7.0 ± 0.5 | 4.9 | -3.8 | -7.2 [-8.8, -5.6] | -10.7 | -14.2 |
| dip | at 09:35 | 2016-21 | 2,913 | 1,000 | +31.6 | 10.0 | 18.9 ± 5.1 | 16.2 | +21.6 | +12.7 [-10.3, +35.8] | +3.3 | -6.2 |
| dip | at 09:35 | 2022-23 | 916 | 915 | -15.0 | 10.0 | 23.3 ± 7.0 | 18.7 | -25.0 | -38.2 [-76.0, -0.5] | -49.9 | -61.5 |
| dip | at 09:35 | 2024-26 | 1,577 | 999 | +52.3 | 10.0 | 35.8 ± 7.2 | 35.8 | +42.3 | +16.6 [-7.6, +40.7] | -1.3 | -19.2 |

### The same in R (one second later)

| Strategy | Period | Net R, measured [95%] | At 1.5x | At 2x |
|---|---|---|---|---|
| dip | 2016-21 | -0.107 [-0.150, -0.065] | -0.187 | -0.266 |
| dip | 2022-23 | -0.153 [-0.211, -0.095] | -0.215 | -0.277 |
| dip | 2024-26 | -0.107 [-0.143, -0.072] | -0.195 | -0.282 |
| orb | 2016-21 | -0.081 [-0.100, -0.063] | -0.118 | -0.155 |
| orb | 2022-23 | -0.105 [-0.140, -0.069] | -0.155 | -0.205 |
| orb | 2024-26 | -0.136 [-0.168, -0.104] | -0.203 | -0.270 |
| vwap_reversion | 2016-21 | -0.055 [-0.066, -0.045] | -0.083 | -0.110 |
| vwap_reversion | 2022-23 | -0.075 [-0.094, -0.057] | -0.111 | -0.146 |
| vwap_reversion | 2024-26 | -0.090 [-0.104, -0.076] | -0.134 | -0.177 |

### Data quality

| Strategy | Version | Period | Fills priced by the old model | Skipped entries | $10,000 larger than the quoted size |
|---|---|---|---|---|---|
| dip | one second later | 2016-21 | 0.1% | 0.0% | 25% |
| dip | one second later | 2022-23 | 0.2% | 0.0% | 23% |
| dip | one second later | 2024-26 | 0.1% | 0.0% | 11% |
| orb | one second later | 2016-21 | 0.0% | 0.0% | 25% |
| orb | one second later | 2022-23 | 0.1% | 0.0% | 20% |
| orb | one second later | 2024-26 | 0.0% | 0.0% | 15% |
| qqq_momentum | one second later | 2016-21 | 0.0% | 0.0% | 0% |
| qqq_momentum | one second later | 2022-23 | 0.0% | 0.0% | 0% |
| qqq_momentum | one second later | 2024-26 | 0.0% | 0.0% | 0% |
| vwap_reversion | one second later | 2016-21 | 0.0% | 0.0% | 21% |
| vwap_reversion | one second later | 2022-23 | 0.3% | 0.0% | 17% |
| vwap_reversion | one second later | 2024-26 | 0.0% | 0.0% | 11% |
| dip | no delay | 2016-21 | 1.6% | 0.0% | 27% |
| dip | no delay | 2022-23 | 0.5% | 0.0% | 19% |
| dip | no delay | 2024-26 | 0.7% | 0.0% | 15% |
| orb | no delay | 2016-21 | 0.0% | 0.0% | 25% |
| orb | no delay | 2022-23 | 0.1% | 0.0% | 20% |
| orb | no delay | 2024-26 | 0.0% | 0.0% | 15% |
| qqq_momentum | no delay | 2016-21 | 0.0% | 0.0% | 0% |
| qqq_momentum | no delay | 2022-23 | 0.0% | 0.0% | 0% |
| qqq_momentum | no delay | 2024-26 | 0.0% | 0.0% | 0% |
| vwap_reversion | no delay | 2016-21 | 0.0% | 0.0% | 20% |
| vwap_reversion | no delay | 2022-23 | 0.3% | 0.0% | 17% |
| vwap_reversion | no delay | 2024-26 | 0.1% | 0.0% | 11% |
| dip | at 09:35 | 2016-21 | 0.0% | 0.0% | 27% |
| dip | at 09:35 | 2022-23 | 0.2% | 0.1% | 19% |
| dip | at 09:35 | 2024-26 | 0.0% | 0.1% | 13% |

### Verdict

- orb: no change
- vwap_reversion: no change
- dip: no change
- qqq_momentum: no change