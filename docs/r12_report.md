# R12: index momentum, a strength score, and bigger bets on strong trades

**Verdict: one lead, no proven edge.** Intraday momentum on QQQ made money after costs in all three periods. The recent
part (2024-26) is too weak to tell from luck. Strength scores for individual stocks failed.

This round was a free search, not pre-registered, at the user's request. Choices were made on 2016-21 only and then
read on the later years. Nothing dated 2026-10-01 or later was loaded. About 2,080 configurations were tried in total (97
on index funds, 7 on funds not seen before, 1,974 stock filter pairs, 6 strength tiers), so some good-looking cells are expected by luck.

- **QQQ, published rules:** positive in 2016-21, 2022-23 and 2024-26, for longs and shorts, with almost no correlation to
  the market. It survives fills 5 minutes late.
- **The profit is lumpy.** 2018 alone made about a third of the ten-year total, and the best 10 days nearly half. One day,
  2025-04-09, made most of the 2024-26 profit.
- **It did not carry over to most other funds.** On seven funds never tested before, it worked on the two technology ones
  (XLK, SMH), which move with QQQ, and lost overall on the other five (DIA, XLF, XLE, GLD, TLT).
- **The published clock time was lucky.** Averaged over ten start times, 2024-26 drops from +4.2 to +2.3 bps a trade, and the
  interval includes zero.
- **It is not general.** SPY faded after 2023, as outside replications found. IWM lost. An exploratory run on the 60 most
  traded stocks of 2016-17 (not in the logged tables) made about 0 before costs and lost 3-4 bps after them.
- **Strength:** the move since yesterday's close. The best cutoff on 2016-21 was 1.00%, and it also helped later. The gap
  between strong and weak trades in 2024-26 was +5.0 bps with an interval of about -3 to +14, so it isn't proven.
- **Sizing up multiplies the result, good or bad.** At 4x on strong trades only, 2024-26 made +16.7% a year at 1 bp costs,
  +12.3% at 2 bps and +4.1% at 4 bps, with a drawdown of 19-22% and a worst day of about -8% (-14.5% in 2016-21).
- **Stock filters and the strength model failed.** The best 50 of 1,974 filter pairs made +23.5 bps where they were picked
  and lost about 10 bps in both later periods. The model's strongest 1% of trades lost in two of three periods.

Limits: costs are assumed (1 bp round trip on index funds), prices are bars and not quotes, sessions with early closes are
skipped, and dividends are ignored for the index funds. The rules were published on SPY data up to early 2024, so only the
part after that is untouched by their authors' choices.

Rerun with `daytrader research r12 --no-log`. Code: `backend/daytrader/research/r12.py`. QQQ and IWM minute bars for
2016-2023 live in the cache folder `sip_split_archive_r12`.

### QQQ by year (dollars on $100,000, ten clock offsets, 1 bp round trip)

| Year | Result | Without its best 5 days |
|---|---|---|
| 2016 | +369 | -6,892 |
| 2017 | +951 | -5,781 |
| 2018 | +29,264 | +13,224 |
| 2019 | -824 | -7,404 |
| 2020 | +8,664 | -2,835 |
| 2021 | +2,983 | -3,580 |
| 2022 | +18,089 | +6,243 |
| 2023 | +11,744 | +5,296 |
| 2024 | +7,549 | -1,170 |
| 2025 | +2,173 | -14,140 |
| 2026 | +2,875 | -4,352 |

The best 10 days made 44% of the total. The best was 2025-04-09 (+9,281); without it, 2024-26 falls from +12,597 to +3,316. Without 2018 the t-stat is 2.37.

### Same rules on funds never tested before (net bps per trade)

| Fund | 2016-21 | 2022-23 | 2024-26 | t, all years | Years up |
|---|---|---|---|---|---|
| XLK | +2.6 [-0.2, +5.4] (n 12,037) | +6.1 [+0.8, +12.0] (n 4,470) | +4.0 [-1.5, +10.3] (n 5,358) | +2.96 | 9 of 11 |
| SMH | +4.0 [+0.6, +7.2] (n 12,145) | +4.1 [-2.4, +11.6] (n 4,442) | +6.1 [-1.2, +14.8] (n 5,232) | +2.98 | 9 of 11 |
| DIA | -0.7 [-2.9, +1.7] (n 12,440) | -0.1 [-3.4, +3.6] (n 4,833) | -1.8 [-4.1, +0.7] (n 6,104) | -1.04 | 2 of 11 |
| XLF | -1.5 [-4.5, +1.2] (n 12,224) | -1.2 [-5.4, +3.3] (n 4,295) | -2.2 [-4.9, +0.8] (n 5,905) | -1.68 | 2 of 11 |
| XLE | -2.0 [-5.1, +1.1] (n 13,299) | -4.9 [-10.8, +1.4] (n 4,200) | -2.6 [-6.2, +1.4] (n 5,821) | -2.20 | 3 of 11 |
| GLD | -1.4 [-2.9, +0.1] (n 11,656) | +2.0 [-0.5, +4.8] (n 4,021) | -0.7 [-3.9, +2.6] (n 5,645) | -0.81 | 4 of 11 |
| TLT | -0.7 [-2.2, +0.9] (n 12,950) | +0.4 [-2.7, +3.6] (n 4,547) | -1.4 [-3.3, +0.5] (n 5,591) | -1.03 | 4 of 11 |

### Published rules, unchanged (net bps per trade, 1 bp round trip)

| | 2016-21 | 2022-23 | 2024-26 |
|---|---|---|---|
| QQQ | +4.6 [+1.9, +7.5] (n 1,245) | +6.8 [+1.3, +12.7] (n 462) | +4.2 [-0.2, +9.4] (n 563) |
| SPY | +1.9 [-0.2, +4.3] (n 1,288) | +4.9 [-0.1, +9.5] (n 471) | -0.5 [-3.5, +2.6] (n 618) |
| IWM | -0.8 [-3.7, +2.3] (n 1,418) | -1.4 [-6.7, +3.4] (n 519) | -4.3 [-8.3, -0.1] (n 632) |

### Is it the settings or the clock?

| | 2016-21 | 2022-23 | 2024-26 |
|---|---|---|---|
| QQQ, half band | +3.8 [+1.4, +6.3] (n 1,879) | +2.8 [-2.8, +8.1] (n 723) | -0.5 [-4.4, +3.1] (n 898) |
| QQQ, 1.5x band | +4.1 [+0.5, +8.0] (n 789) | +5.1 [-1.5, +12.2] (n 307) | +3.0 [-1.6, +7.9] (n 388) |
| QQQ, 2x band | +1.4 [-3.1, +5.7] (n 499) | +1.6 [-6.2, +9.7] (n 171) | +4.3 [-1.9, +11.6] (n 234) |
| QQQ, 3x band | +3.1 [-4.2, +10.9] (n 198) | +11.9 [-10.8, +37.2] (n 25) | +6.2 [-9.3, +24.1] (n 77) |
| QQQ, 60-day band | +5.3 [+1.8, +8.6] (n 1,121) | +7.3 [+1.6, +13.7] (n 456) | +1.7 [-3.4, +7.2] (n 553) |
| QQQ, every 15 min | +2.9 [+0.6, +5.1] (n 1,658) | +4.6 [+0.2, +9.6] (n 620) | +1.5 [-1.8, +5.7] (n 731) |
| QQQ, every 60 min | +5.8 [+2.1, +9.8] (n 938) | +11.0 [+3.0, +19.2] (n 341) | +5.5 [-0.6, +12.2] (n 421) |
| QQQ, fill 5 min late | +3.8 [+1.2, +6.6] (n 1,245) | +5.4 [+0.1, +11.1] (n 462) | +2.6 [-1.5, +7.9] (n 563) |
| **QQQ, average of ten clock offsets** | +3.4 [+0.8, +6.1] (n 12,263) | +6.6 [+1.4, +11.7] (n 4,512) | +2.3 [-2.5, +7.6] (n 5,476) |
| **SPY, average of ten clock offsets** | +1.3 [-0.7, +3.5] (n 12,506) | +4.3 [+0.3, +8.7] (n 4,574) | -0.4 [-3.3, +2.7] (n 5,964) |
| **IWM, average of ten clock offsets** | -1.1 [-3.6, +1.5] (n 13,608) | -2.1 [-6.0, +2.6] (n 4,962) | -2.5 [-6.1, +1.5] (n 5,877) |

### Strength: only trade when the index has already moved this much since yesterday's close

Net bps per trade / Sharpe, ten clock offsets.

| | 2016-21 | 2022-23 | 2024-26 |
|---|---|---|---|
| QQQ > 0.00% | +3.4 / +0.98 | +6.6 / +1.78 | +2.3 / +0.54 |
| QQQ > 0.25% | +3.5 / +1.00 | +6.6 / +1.78 | +2.4 / +0.55 |
| QQQ > 0.50% | +4.5 / +1.06 | +6.8 / +1.75 | +3.1 / +0.65 |
| QQQ > 0.75% | +5.9 / +1.10 | +8.1 / +1.84 | +4.1 / +0.70 |
| QQQ > 1.00% | +7.8 / +1.12 | +9.6 / +1.90 | +4.9 / +0.69 |
| QQQ > 1.25% | +9.9 / +1.08 | +9.8 / +1.68 | +4.6 / +0.45 |
| QQQ > 1.50% | +11.5 / +0.95 | +8.4 / +1.23 | +3.5 / +0.40 |
| QQQ > 2.00% | +12.5 / +0.64 | +7.8 / +0.73 | +6.6 / +0.43 |
| SPY > 0.00% | +1.3 / +0.50 | +4.3 / +1.43 | -0.4 / -0.17 |
| SPY > 0.25% | +1.7 / +0.57 | +4.4 / +1.44 | -0.4 / -0.16 |
| SPY > 0.50% | +3.0 / +0.72 | +5.5 / +1.58 | -0.5 / -0.13 |
| SPY > 0.75% | +3.8 / +0.65 | +5.7 / +1.42 | +1.0 / +0.18 |
| SPY > 1.00% | +2.9 / +0.38 | +5.7 / +1.20 | +1.5 / +0.19 |
| SPY > 1.25% | +1.3 / +0.14 | +5.1 / +0.84 | +0.3 / +0.02 |
| SPY > 1.50% | -1.4 / -0.11 | +4.5 / +0.59 | +0.1 / +0.01 |
| SPY > 2.00% | +0.6 / +0.02 | +0.2 / +0.02 | +7.7 / +0.26 |

Best cutoff on 2016-21: QQQ 1.00%, SPY 0.50%.

### QQQ: betting more on strong trades (position as a multiple of the account)

Yearly return / worst drawdown / worst day.

| Sizing | Round trip | 2016-21 | 2022-23 | 2024-26 |
|---|---|---|---|---|
| always 1x | 1 bps | +6.9% / -6.0% / -3.6% | +15.8% / -4.0% / -1.4% | +4.3% / -7.8% / -2.2% |
| always 1x | 2 bps | +4.7% / -8.0% / -3.6% | +13.2% / -4.1% / -1.4% | +2.3% / -9.4% / -2.2% |
| always 1x | 4 bps | +0.5% / -13.0% / -3.7% | +8.2% / -4.4% / -1.5% | -1.7% / -12.5% / -2.2% |
| always 4x | 1 bps | +26.8% / -23.2% / -14.5% | +72.3% / -15.3% / -5.6% | +14.1% / -28.9% / -8.6% |
| always 4x | 2 bps | +16.9% / -29.4% / -14.6% | +57.3% / -15.7% / -5.8% | +5.3% / -33.7% / -8.7% |
| always 4x | 4 bps | -0.8% / -43.7% / -14.8% | +31.2% / -17.0% / -6.0% | -10.3% / -42.4% / -8.8% |
| strong only, 1x | 1 bps | +6.0% / -6.0% / -3.6% | +14.4% / -3.6% / -1.4% | +4.6% / -5.0% / -2.0% |
| strong only, 1x | 2 bps | +5.2% / -6.1% / -3.6% | +12.8% / -3.8% / -1.4% | +3.6% / -5.3% / -2.0% |
| strong only, 1x | 4 bps | +3.6% / -6.3% / -3.7% | +9.6% / -4.1% / -1.5% | +1.6% / -6.0% / -2.1% |
| weak 1x, strong 4x | 1 bps | +25.1% / -23.2% / -14.5% | +67.8% / -13.7% / -5.6% | +16.3% / -17.8% / -8.2% |
| weak 1x, strong 4x | 2 bps | +19.8% / -23.5% / -14.6% | +57.2% / -14.2% / -5.8% | +10.8% / -20.9% / -8.2% |
| weak 1x, strong 4x | 4 bps | +9.8% / -24.1% / -14.8% | +37.9% / -15.3% / -6.0% | +0.5% / -26.8% / -8.4% |
| strong only, 4x | 1 bps | +24.1% / -23.2% / -14.5% | +66.0% / -14.0% / -5.6% | +16.7% / -18.7% / -8.1% |
| strong only, 4x | 2 bps | +20.4% / -23.5% / -14.6% | +56.8% / -14.5% / -5.8% | +12.3% / -19.9% / -8.1% |
| strong only, 4x | 4 bps | +13.2% / -24.1% / -14.8% | +39.9% / -15.6% / -6.0% | +4.1% / -22.3% / -8.2% |

QQQ, all trades, ten clocks: t = 3.33 over the whole sample and 0.90 in 2024-26. At the 2024-26 rate it would take about 14 years of new data to tell it from luck.

### Other index ideas (net bps per trade)

| | 2016-21 | 2022-23 | 2024-26 |
|---|---|---|---|
| QQQ first 30 min -> last 30 min | -0.4 [-2.2, +1.4] (n 1,490) | -3.3 [-6.1, -0.0] (n 497) | -0.8 [-2.8, +1.5] (n 684) |
| QQQ day so far -> last 30 min | +0.6 [-1.1, +2.4] (n 1,491) | +1.5 [-1.6, +4.6] (n 498) | -3.1 [-5.2, -1.0] (n 683) |
| QQQ gap fade (>0.5 sd) | -6.2 [-14.7, +3.2] (n 517) | +9.6 [-12.6, +35.5] (n 156) | +1.2 [-9.9, +14.5] (n 262) |
| QQQ gap follow (>1 sd) | +1.8 [-18.1, +22.2] (n 139) | -21.7 [-89.6, +37.7] (n 36) | -8.4 [-34.7, +16.2] (n 96) |
| QQQ buy after a >1 sd down day | +14.0 [-3.4, +32.1] (n 191) | -11.0 [-43.4, +21.5] (n 77) | +13.0 [-6.7, +33.3] (n 98) |
| QQQ buy after 3 down days | +9.9 [-16.7, +35.5] (n 92) | +43.9 [+2.0, +90.6] (n 56) | +12.5 [-14.7, +39.2] (n 48) |
| QQQ first 5 min direction -> close | +5.1 [+0.3, +9.9] (n 1,479) | -3.4 [-14.6, +8.4] (n 497) | +2.4 [-5.9, +10.0] (n 681) |
| QQQ first 15 min direction -> close | +1.1 [-3.4, +5.5] (n 1,484) | +9.4 [-1.2, +20.7] (n 498) | +6.0 [-1.2, +13.2] (n 682) |
| QQQ first 30 min direction -> close | +2.5 [-2.2, +7.1] (n 1,487) | +3.2 [-7.6, +14.4] (n 497) | +2.4 [-4.1, +9.2] (n 682) |
| QQQ move >1 sd by 10:30 -> close | +5.9 [-4.0, +16.4] (n 272) | +3.9 [-22.9, +27.9] (n 78) | -1.2 [-17.4, +13.7] (n 140) |
| QQQ move >2 sd by 10:30 -> close | +29.5 [+3.5, +55.9] (n 45) | +103.3 [+nan, +nan] (n 3) | +45.7 [+7.1, +85.7] (n 21) |
| QQQ move >1 sd by 11:30 -> close | +4.6 [-4.2, +13.1] (n 329) | +7.7 [-9.2, +24.1] (n 106) | +4.2 [-6.8, +13.5] (n 172) |
| QQQ move >2 sd by 11:30 -> close | -2.6 [-25.1, +17.5] (n 57) | +58.7 [+20.2, +99.7] (n 7) | +55.7 [+22.5, +87.2] (n 22) |
| QQQ move >1 sd by 12:30 -> close | +1.6 [-5.3, +8.1] (n 369) | +15.0 [-4.2, +31.0] (n 114) | +1.3 [-8.5, +10.4] (n 178) |
| QQQ move >2 sd by 12:30 -> close | +8.1 [-8.0, +23.7] (n 64) | -22.0 [-126.7, +51.3] (n 12) | +17.8 [-12.5, +46.7] (n 31) |
| QQQ move >1 sd by 13:30 -> close | +3.0 [-4.8, +10.5] (n 378) | +15.7 [-0.0, +30.1] (n 106) | +1.1 [-6.2, +9.7] (n 195) |
| QQQ move >2 sd by 13:30 -> close | -0.8 [-13.5, +12.7] (n 71) | -12.3 [-95.5, +53.4] (n 12) | +31.1 [+8.5, +61.5] (n 37) |

Rules with an interval above zero in all three periods, over all three funds: 0 of 51.

### Stocks: every pair of filters (09:46 to 15:55, beta-hedged, net bps)

1,974 pairs and sides tried. 9% made money on 2016-21. The best 50 of them averaged **+23.5** on 2016-21, then **-10.1** in 2022-23 and **-9.3** in 2024-26. Positive in both later periods: 6 of 50.

| Best 10 on 2016-21 | 2016-21 (n) | 2022-23 (n) | 2024-26 (n) |
|---|---|---|---|
| short: r1 lowest 2% and earn today | +39 (209) | -4 (63) | -67 (80) |
| short: gap lowest 10% and rvol lowest 2% | +34 (726) | -7 (155) | -3 (247) |
| short: rvol lowest 10% and r5 lowest 2% | +41 (450) | -20 (112) | +2 (194) |
| short: r20 top 2% and m_day top 10% | +26 (1031) | -0 (313) | -6 (377) |
| short: r5 top 2% and breadth lowest 10% | +17 (1237) | -6 (665) | -2 (351) |
| short: move lowest 2% and rel top 2% | +31 (374) | +48 (112) | +6 (287) |
| short: gap lowest 2% and adr top 2% | +71 (471) | -337 (21) | -43 (77) |
| short: move lowest 2% and sec top 2% | +27 (272) | +44 (84) | -16 (170) |
| short: rvol lowest 2% and r5 lowest 10% | +54 (772) | -12 (212) | +2 (356) |
| short: rvol lowest 10% and sec top 2% | +13 (535) | +4 (122) | -17 (462) |

### Stocks: a model's strength score (net bps, beta-hedged; each year scored by models trained on earlier years)

| Strongest | 2019-21 | 2022-23 | 2024-26 |
|---|---|---|---|
| 100.0% | -8.9 [-11.1, -6.7] (n 378,551) | -4.9 [-7.0, -3.0] (n 250,514) | -5.5 [-7.5, -3.6] (n 343,185) |
| 10.0% | -4.8 [-10.6, +1.1] (n 36,401) | -6.3 [-12.7, +0.1] (n 25,416) | +1.9 [-4.7, +10.0] (n 35,408) |
| 3.0% | -8.5 [-19.6, +2.2] (n 11,546) | -9.4 [-21.7, +4.0] (n 8,482) | +16.5 [+1.2, +36.6] (n 9,140) |
| 1.0% | -10.4 [-29.9, +9.0] (n 4,503) | -15.0 [-37.7, +9.6] (n 2,973) | +42.5 [+9.4, +87.0] (n 2,247) |
| 0.3% | -6.4 [-47.9, +28.8] (n 1,583) | -27.4 [-69.8, +12.9] (n 941) | +55.4 [-7.9, +135.9] (n 393) |
| 0.1% | -3.7 [-74.2, +44.2] (n 601) | -41.9 [-117.4, +34.7] (n 310) | +1.3 [-99.3, +128.0] (n 62) |

Configurations logged: 104.

## Hypothetical run through the app's gates (added 2026-12-25, rules committed before any result)

**Verdict: the gates did not add value.** The question was whether the model, risk and daily-budget gates could stand in for a
person's judgement on the QQQ strategy. Gate 1 was assumed on, in this simulation only. Rules: `research/r12_gates.py`.

- **All gates, 2022-26, $100,000 account:** 75 trades, +$930 in total over almost five years. The average trade made +5.0 bps
  with an interval of -4.3 to +15.4, so it could be luck. At the app's cost floor (4 bps) it made +$372.
- **The model did not pick better trades on new years.** It looked excellent on 2018-21, where it was chosen: approved trades beat
  all trades by +12.4 bps. On 2022-26 the gap was +0.7 [-5.7, +7.9]. In 2024-26 alone its approved trades lost 3.9 bps each. The
  other three models had no reliable gain either.
- **It skipped the days that matter.** The best 10 days made $5,773 of the $6,211 earned without the model. With it, no trade was
  taken on any of them.
- **The app's "one signal per side per day" rule also costs money here.** Without it the account made +$10,766 instead of +$6,211.
  On 2025-04-09 the first long lost and the rule then blocked the long that gained 10%.
- **Risk gate:** it blocked almost nothing. It does cap each position at 25% of the account, so profits and losses are about a quarter of
  the $100,000-per-trade figures above. **The daily budget never blocked a trade.**

2022-26 is unseen for the model, not for the strategy: QQQ was picked with those years in view. The holdout was not loaded.
Fills at the next minute's open with no human delay are assumed, and the planned stop only sets the size.
Rerun with `daytrader research r12-gates --no-log`.

### Choosing the model on 2018-21 (QQQ, ten clocks)

| Model | Approved | Net bps, approved | Net bps, all | Daily Sharpe, approved |
|---|---|---|---|---|
| app recipe, QQQ only | 98% | +4.8 | +4.9 | +1.26 |
| app recipe, ten funds | 30% | +6.9 | +4.9 | +1.11 |
| size regression, ten funds | 17% | +17.2 | +4.9 | +1.67 |
| linear, ten funds | 11% | +6.1 | +4.9 | +0.36 |

Kept: **size regression, ten funds**.

### Do the approved trades beat all trades? (net bps per trade, 1 bp round trip)

| Model | Years | All | Approved | Rejected | Approved minus all |
|---|---|---|---|---|---|
| app recipe, QQQ only | 2018-21 | +4.9 | +4.8 (98%) | +6.6 | -0.0 [-0.4, +0.3] |
| app recipe, QQQ only | 2022-26 | +4.2 | +7.4 (35%) | +2.5 | +3.1 [-1.8, +8.0] |
| app recipe, ten funds | 2018-21 | +4.9 | +6.9 (30%) | +4.0 | +2.0 [-2.5, +6.8] |
| app recipe, ten funds | 2022-26 | +4.2 | +7.7 (17%) | +3.6 | +3.5 [-2.0, +9.5] |
| **size regression, ten funds** | 2018-21 | +4.9 | +17.2 (17%) | +2.4 | +12.4 [+4.1, +22.0] |
| **size regression, ten funds** | 2022-26 | +4.2 | +4.9 (14%) | +4.1 | +0.7 [-5.7, +7.9] |
| linear, ten funds | 2018-21 | +4.9 | +6.1 (11%) | +4.7 | +1.2 [-13.2, +17.1] |
| linear, ten funds | 2022-26 | +4.2 | +7.1 (1%) | +4.2 | +2.9 [-26.6, +28.2] |

### $100,000 account, 2022-26, unseen by the model

| Run | Trades | Win | Net bps | Profit (worst to best clock) | Sharpe | Worst drop |
|---|---|---|---|---|---|---|
| every signal, risk and budget gates only | 973 | 39% | +4.3 [+0.8, +8.1] | +10,766 (+6,221 to +14,152) | +1.02 | -2.9% |
| + one signal per side per day | 692 | 39% | +3.6 [-0.5, +7.6] | +6,211 (+3,273 to +9,202) | +0.80 | -3.9% |
| + model gate = **all gates** | 75 | 45% | +5.0 [-4.3, +15.4] | +930 (-763 to +2,150) | +0.47 | -1.5% |
| all gates, 4 bps round trip (the app's cost floor) | 75 | 45% | +2.0 [-7.3, +12.4] | +372 (-1,337 to +1,577) | +0.19 | -1.7% |

Signals per clock: model 620, repeat 301, taken 75, risk 3. Average position 25% of the starting account.

| Year | All gates | Without the model gate |
|---|---|---|
| 2022 | +749 | +3,031 |
| 2023 | +544 | +1,687 |
| 2024 | -186 | +2,516 |
| 2025 | -188 | -1,347 |
| 2026 | +12 | +324 |

### $100,000 account, 2018-21, used to choose the model

| Run | Trades | Win | Net bps | Profit (worst to best clock) | Sharpe | Worst drop |
|---|---|---|---|---|---|---|
| every signal, risk and budget gates only | 801 | 39% | +4.8 [+1.0, +8.9] | +10,140 (+7,041 to +14,194) | +1.24 | -3.0% |
| + one signal per side per day | 574 | 38% | +4.0 [-0.9, +8.7] | +5,932 (+3,117 to +12,620) | +0.86 | -4.6% |
| + model gate = **all gates** | 83 | 53% | +18.2 [+6.0, +32.2] | +3,794 (+3,119 to +5,100) | +1.31 | -0.9% |
| all gates, 4 bps round trip (the app's cost floor) | 83 | 53% | +15.2 [+3.0, +29.2] | +3,158 (+2,483 to +4,493) | +1.11 | -1.1% |

Signals per clock: model 495, repeat 244, taken 83, risk 2. Average position 25% of the starting account.

| Year | All gates | Without the model gate |
|---|---|---|
| 2018 | +2,077 | +6,133 |
| 2019 | +423 | -192 |
| 2020 | +316 | +491 |
| 2021 | +978 | -500 |
