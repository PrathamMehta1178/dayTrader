# R13: hold instead of selling at a loss

**Verdict: no rule passes.** Holding losers until they recover wins about 99% of closed trades and still ends far behind owning
the market. Rules, judging and predictions were committed before any result (`research/exp_r13.py`), with one amendment after the first run.

$10,000 from October 2016 to September 2026, after costs, with open positions counted at their current price:

| | $10,000 became |
|---|---|
| Hold QQQ | $67,198 |
| Hold SPY | $41,498 |
| Buy dips, never sell at a loss | $17,478 |
| Buy dips, sell normally | $15,329 |
| Random stocks, never sell at a loss | $22,014 |
| Random stocks, sell normally | $16,269 |

- **The win rate is an illusion.** "Never sell at a loss" on dips won 99% of closed trades. The account still held 10 stocks, all bought
  earlier and past their exit signal, some down 45-80% and one bought in 2016. On average 60% of its money sat in such losers.
- **Holding did better than selling only because it trades less.** With costs at zero, selling won: dips in random order $29,253 against
  $21,808, random stocks $27,230 against $21,244. Breakouts were the exception ($19,370 against $22,140). (Diagnostic after the fact, not logged.)
- **It isn't skill.** Random stocks held the same way did as well as dips.
- **Failures and luck.** Only a few accounts held a company that went to zero. Restricting the test to today's members, which hides failures,
  would have shown $37,373 for dips instead of $17,478. One account is mostly luck: with dips in random order, 20 accounts ended between $11,620 and $26,381.
- **QQQ momentum got worse in the bad year.** Carrying its losing longs overnight turned 2022 from +20% into -31%.
- **Crash test.** On the Nasdaq-100 since 1986, "buy dips, never sell at a loss" won 100% of 190 trades. One was bought on 2000-03-30 and
  sold on 2014-11-24, 14.7 years later, after a drop of 82%.
- **Best of the round, not a pass: trend + momentum.** Hold QQQ above its 200-day average, otherwise run R12's momentum trades. $69,115 against $67,198 for
  holding QQQ, with a worst drop of 27% against 35%. It earned less than QQQ in 2016-21 and marginally less in 2024-26. All of its lead came from 2018 and 2022,
  the same years that made R12's result, so this is the same lead again and not new evidence. Its lead over SPY since 2022 is +7.6% a year [-3.8, +19.2].
- **The trend rule alone** cut the worst drop to 23% (43% against 83% in the crash test) and earned less than holding.

**Prediction check:** wins above 90%, no win over SPY, trend rule safer but poorer, no pass: all as predicted.

**Independent check.** A second simulator was written from the rules by an agent that did not see this code. Breakout and random accounts matched to the
cent on every day. Half of the dip accounts first differed because of rounding when a close exactly equals its 5-day average. With ties defined (amendment 1)
and that one rule applied to a copy of the second simulator, all 48 compared accounts match to the cent. The QQQ and index accounts were
tested on hand-worked examples only. Dip buying with normal exits on R6's stocks makes +51 bps a trade in 2024-26, against R6's +52.

**Limits.** Daily opens are assumed to be tradable at 5 bps a side. No taxes. Renamed companies can fill two slots. QQQ and SPY had one of their best decades,
which no strategy with idle cash could match. 2022-26 was seen in earlier rounds. The holdout was not loaded.

Rerun with `daytrader research r13 --no-log`. Index files (QQQ daily, Nasdaq-100 and T-bill rates from FRED, all ending 2026-09-30) are in the cache folder `r13_index`.

### Every rule, after costs

| Rule | $10,000 became | 2016-21 | 2022-23 | 2024-26 | Worst drop | Trades | Win rate | Worst trade | Longest hold (sessions) | Money stuck | Failed | Still stuck at the end |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hold-SPY | 41,498 | +143% | +3% | +66% | -34% |  |  |  |  |  |  |  |
| hold-QQQ | 67,198 | +251% | +5% | +83% | -35% |  |  |  |  |  |  |  |
| trend | 49,367 | +163% | +12% | +67% | -23% |  |  |  |  |  |  |  |
| trend+momentum | 69,115 | +181% | +35% | +83% | -27% | 289 | 43% | -5% | 0 | 0% | 0.0 | 0.0 |
| dip-hold | 22,032 | +44% | +7% | +42% | -29% | 68 | 100% | 0% | 353 | 0% | 0.0 | 0.0 |
| dip/normal | 15,329 | +50% | +12% | -9% | -28% | 6203 | 61% | -27% | 10 | 6% | 0.0 | 1.0 |
| dip/nostop | 17,239 | +42% | +16% | +5% | -33% | 5572 | 63% | -36% | 10 | 8% | 0.0 | 1.0 |
| dip/never | 17,478 | +51% | +7% | +9% | -36% | 649 | 99% | -80% | 2493 | 60% | 0.0 | 10.0 |
| dip/giveup | 28,512 | +85% | +21% | +28% | -38% | 1256 | 97% | -53% | 252 | 68% | 0.0 | 10.0 |
| breakout/normal | 17,262 | +65% | -2% | +7% | -27% | 1198 | 35% | -31% | 40 | 1% | 0.0 | 0.0 |
| breakout/nostop | 20,469 | +82% | -5% | +18% | -29% | 927 | 45% | -40% | 40 | 2% | 0.0 | 0.4 |
| breakout/never | 22,540 | +85% | +2% | +20% | -32% | 258 | 99% | -100% | 2467 | 52% | 0.1 | 8.4 |
| breakout/giveup | 23,376 | +93% | +0% | +20% | -35% | 391 | 92% | -100% | 252 | 49% | 0.1 | 7.8 |
| random/normal | 16,269 | +62% | -11% | +14% | -43% | 5184 | 52% | -49% | 6 | 7% | 0.0 | 1.4 |
| random/nostop | 18,838 | +55% | -0% | +21% | -43% | 5010 | 53% | -54% | 6 | 9% | 0.0 | 0.1 |
| random/never | 22,014 | +83% | +6% | +13% | -35% | 569 | 100% | -100% | 2500 | 64% | 0.1 | 9.8 |
| random/giveup | 23,095 | +90% | +5% | +16% | -41% | 929 | 96% | -100% | 252 | 70% | 0.1 | 9.3 |
| momentum/normal | 20,219 | +41% | +29% | +12% | -8% | 959 | 43% | -2% | 0 | 0% | 0.0 | 0.0 |
| momentum/nostop | 20,636 | +40% | +31% | +13% | -8% | 959 | 43% | -5% | 0 | 0% | 0.0 | 0.0 |
| momentum/never | 22,535 | +68% | +4% | +30% | -35% | 514 | 49% | -4% | 517 | 0% | 0.0 | 0.0 |
| momentum/giveup | 18,314 | +68% | -16% | +30% | -35% | 584 | 49% | -30% | 252 | 0% | 0.0 | 0.0 |

### Verdict (lead over SPY in % a year since 2022)

| Rule | Lead [95%] | Beats in both later periods | At double costs | Worst drop vs SPY | Pass |
|---|---|---|---|---|---|
| trend | +1.7 [-9.9, +13.3] | hold-SPY: yes, hold-QQQ: no | hold-SPY: yes, hold-QQQ: no | -23% vs -34% | no |
| trend+momentum | +7.6 [-3.8, +19.2] | hold-SPY: yes, hold-QQQ: no | hold-SPY: yes, hold-QQQ: no | -27% vs -34% | no |
| dip-hold | -1.9 [-12.5, +8.6] | hold-SPY: no, hold-QQQ: no | hold-SPY: no, hold-QQQ: no | -29% vs -34% | no |
| dip/normal | -11.0 [-25.5, +2.9] | hold-SPY: no, random/normal: no | hold-SPY: no, random/normal: no | -28% vs -34% | no |
| dip/nostop | -7.2 [-20.8, +6.4] | hold-SPY: no, dip/normal: yes, random/nostop: no | hold-SPY: no, dip/normal: yes, random/nostop: no | -33% vs -34% | no |
| dip/never | -9.1 [-19.7, +1.1] | hold-SPY: no, dip/normal: no, random/never: no | hold-SPY: no, dip/normal: yes, random/never: yes | -36% vs -34% | no |
| dip/giveup | -2.4 [-13.2, +8.0] | hold-SPY: no, dip/normal: yes, random/giveup: yes | hold-SPY: no, dip/normal: yes, random/giveup: yes | -38% vs -34% | no |
| breakout/normal | -11.0 [-21.4, -1.3] | hold-SPY: no, random/normal: no | hold-SPY: no, random/normal: yes | -27% vs -34% | no |
| breakout/nostop | -9.4 [-20.3, +0.5] | hold-SPY: no, breakout/normal: no, random/nostop: no | hold-SPY: no, breakout/normal: no, random/nostop: yes | -29% vs -34% | no |
| breakout/never | -7.9 [-15.9, -0.6] | hold-SPY: no, breakout/normal: yes, random/never: no | hold-SPY: no, breakout/normal: yes, random/never: yes | -32% vs -34% | no |
| breakout/giveup | -7.8 [-15.3, -0.9] | hold-SPY: no, breakout/normal: yes, random/giveup: no | hold-SPY: no, breakout/normal: yes, random/giveup: no | -35% vs -34% | no |
| random/normal | -11.5 [-18.0, -4.9] | hold-SPY: no | hold-SPY: no | -43% vs -34% | no |
| random/nostop | -7.4 [-14.5, -0.8] | hold-SPY: no, random/normal: yes | hold-SPY: no, random/normal: yes | -43% vs -34% | no |
| random/never | -8.1 [-15.6, -1.0] | hold-SPY: no, random/normal: no | hold-SPY: no, random/normal: yes | -35% vs -34% | no |
| random/giveup | -7.4 [-14.6, -0.4] | hold-SPY: no, random/normal: yes | hold-SPY: no, random/normal: yes | -41% vs -34% | no |
| momentum/normal | -4.9 [-19.3, +9.2] | hold-SPY: no | hold-SPY: no | -8% vs -34% | no |
| momentum/nostop | -4.4 [-18.8, +9.9] | hold-SPY: no, momentum/normal: yes | hold-SPY: no, momentum/normal: yes | -8% vs -34% | no |
| momentum/never | -4.9 [-13.4, +4.1] | hold-SPY: no, momentum/normal: no | hold-SPY: no, momentum/normal: no | -35% vs -34% | no |
| momentum/giveup | -9.5 [-18.3, -1.1] | hold-SPY: no, momentum/normal: no | hold-SPY: no, momentum/normal: no | -35% vs -34% | no |

### Checks (what $10,000 became)

| Rule | Main | Double costs | Only today's members | Cash earns T-bills |
|---|---|---|---|---|
| dip/normal | 15,329 | 8,255 | 23,513 | 15,874 |
| dip/nostop | 17,239 | 9,886 | 30,198 | 17,725 |
| dip/never | 17,478 | 18,775 | 37,373 | 18,955 |
| dip/giveup | 28,512 | 20,852 | 34,944 | 29,301 |
| breakout/normal | 17,262 | 15,384 | 26,558 | 17,430 |
| breakout/nostop | 20,469 | 18,717 | 37,467 | 20,540 |
| breakout/never | 22,540 | 24,794 | 35,726 | 23,769 |
| breakout/giveup | 23,376 | 23,967 | 39,986 | 23,838 |
| random/normal | 16,269 | 9,720 | 25,649 | 16,367 |
| random/nostop | 18,838 | 11,438 | 32,627 | 18,850 |
| random/never | 22,014 | 19,044 | 35,662 | 23,531 |
| random/giveup | 23,095 | 22,867 | 37,339 | 23,707 |

### Dip buying with the dips taken in random order (20 accounts, amendment 1)

| Exit | $10,000 became, average | Lowest and highest account | 2016-21 | 2022-23 | 2024-26 |
|---|---|---|---|---|---|
| normal | 15,366 | 12,171 to 22,423 | +36% | +1% | +11% |
| nostop | 17,618 | 13,266 to 31,420 | +42% | +6% | +16% |
| never | 19,141 | 11,620 to 26,381 | +61% | +9% | +9% |
| giveup | 22,815 | 15,263 to 30,110 | +77% | +10% | +18% |

### Year by year

| Year | hold-SPY | hold-QQQ | trend | trend+momentum | dip-hold | dip/normal | dip/never | random/normal | random/never | momentum/nostop | momentum/never |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2016 | +5% | +1% | +1% | +1% | +1% | -2% | +1% | +3% | +5% | -0% | -0% |
| 2017 | +22% | +33% | +33% | +33% | +9% | +4% | +7% | +12% | +13% | +1% | +3% |
| 2018 | -5% | -0% | -1% | +7% | -9% | -11% | -11% | -8% | -8% | +19% | +4% |
| 2019 | +31% | +39% | +16% | +18% | +21% | +13% | +24% | +22% | +25% | +1% | +14% |
| 2020 | +18% | +49% | +35% | +31% | +7% | +24% | +3% | +4% | +6% | +8% | +26% |
| 2021 | +29% | +27% | +27% | +27% | +10% | +18% | +22% | +20% | +27% | +7% | +9% |
| 2022 | -18% | -32% | -17% | -2% | -26% | -2% | +0% | -18% | -5% | +20% | -31% |
| 2023 | +26% | +55% | +36% | +38% | +45% | +15% | +6% | +8% | +12% | +9% | +51% |
| 2024 | +25% | +26% | +26% | +26% | +16% | +13% | +5% | +8% | +3% | +4% | +11% |
| 2025 | +18% | +21% | +13% | +21% | +10% | -9% | -1% | +8% | +3% | +2% | +5% |
| 2026 | +13% | +21% | +18% | +20% | +12% | -12% | +4% | -3% | +6% | +6% | +12% |

### Crash test: Nasdaq-100 index, 1986-10-16 to 2026-09-30, no dividends

| Rule | $10,000 became | Worst drop | Longest time below an earlier high (years) | 2000-2002 | 2008 |
|---|---|---|---|---|---|
| hold | 2,143,148 | -83% | 15.6 | -73% | -42% |
| trend | 915,890 | -43% | 7.6 | -24% | -11% |
| dip-hold | 192,855 | -82% | 14.8 | -74% | -42% |

dip-hold: 190 trades, 100% won. Longest hold: bought 2000-03-30, sold 2014-11-24 (14.7 years).

