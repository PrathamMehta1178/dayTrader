# Research summary: fourteen rounds looking for an edge

**Short version:** we tried hard, and fairly, to find a day-trading strategy that makes money after trading costs on
US stocks using free data. Nothing passed. The strategies are real and the signals are sometimes real, but the
profit per trade is smaller than what it costs to trade. That is why every strategy in the app runs in **shadow mode**.

This page is the readable version. The full lab notebook is [RESEARCH.md](RESEARCH.md); every run is a row in
[experiments.csv](experiments.csv) (1,174 rows); seven rounds have full reports:
[r8_report.md](r8_report.md), [r10_report.md](r10_report.md), [r11_report.md](r11_report.md), [r12_report.md](r12_report.md), [r13_report.md](r13_report.md), [r14_report.md](r14_report.md) and [r15_report.md](r15_report.md).

- [Words you need](#words-you-need)
- [How we tested (so we couldn't fool ourselves)](#how-we-tested-so-we-couldnt-fool-ourselves)
- [The scorecard](#the-scorecard)
- [The one picture that explains it](#the-one-picture-that-explains-it)
- [What each round taught us](#what-each-round-taught-us)
- [What we learned overall](#what-we-learned-overall)
- [What's left](#whats-left)

## Words you need

| Term | Meaning |
|---|---|
| **R** | The money you planned to risk on a trade (entry minus stop, times shares). +1R means you made what you risked; -1R means you hit your stop. |
| **bps** (basis points) | Hundredths of a percent: 10 bps = 0.10%. Used to measure a trade's result as a share of the position, so wide and tight stops compare fairly. |
| **Gross / cost / net** | Gross is the result before costs. Cost is slippage: you buy a bit above and sell a bit below the quoted price, modelled as max(2 bps, 10% of the stock's typical 1-minute range) on each side. **Net = gross - cost**, and net is what counts. |
| **Setup** | A moment when a strategy's rules all pass, e.g. "price broke the 15-minute opening range on high volume". |
| **ORB** | Opening Range Breakout: trade in the direction a stock breaks out of its first 15 minutes. |
| **VWAP reversion** | Bet that a stock stretched far from its volume-weighted average price snaps back. |
| **Shadow mode** | The engine still finds and records setups, but never shows them as trades. Later we score what they would have done. |
| **Confidence interval (CI)** | The range the true average probably sits in (95%). If it includes 0, the result could be luck. |
| **AUC** | How well a model ranks winners above losers. 0.50 is a coin flip, 1.0 is perfect. |
| **IC** (information coefficient) | The correlation between a score and the next return across all stocks on a day. +0.02 is small but useful if it's stable. |
| **Sharpe ratio** | Return divided by its volatility, per year. Above 1 is good. **Deflated Sharpe** discounts it for the number of things tried. |
| **Holdout** | Data locked away (2026-10-01 onward) for one final honest test. No research round used it, but the first ML model did, before it was locked ([details](#how-we-tested-so-we-couldnt-fool-ourselves)). |

## How we tested (so we couldn't fool ourselves)

With enough tries, something always looks good by luck. We used the rules professional researchers use:

1. **Write the hypothesis and the pass bar down first**, committed to git before any result exists.
2. **Split time into periods**, and only tune on the first one:

```mermaid
gantt
    title Data periods (later rounds)
    dateFormat YYYY-MM-DD
    axisFormat %Y
    section Used
    Discovery: tune and choose      :2016-01-04, 2021-12-31
    Check: first out-of-sample test  :2022-01-03, 2023-12-29
    Confirmation: frozen rules only  :2024-01-02, 2026-09-30
    section Locked for research
    Locked holdout                   :crit, 2026-10-01, 2026-12-31
```

3. **Compare against a fair baseline**: random entries on the same stock, side and day, so "the market went up"
   doesn't count as skill.
4. **Count every configuration tried** and raise the bar to match (Bonferroni, Holm or deflated Sharpe).
5. **Pass bar** for a trade strategy: net at least +0.10R per trade with the CI above 0, at least 300 trades,
   positive in at least 2 of 3 months and in every half-year. For R10's baskets: net Sharpe at least 1.0 with the CI
   above 0, and positive at twice the costs.

No research round used the holdout. Nothing came close enough to justify the one look it allows.

**One exception, from before the lock:** the first ML model (`20261221-150852`) was trained on data through 2026-12-18 and
tested on 2026-10-08 to 2026-12-18. So for ORB, VWAP reversion and that model, only later trading days are truly unseen.

## The scorecard

| Round | Question | What we tried | Best honest result (net) | Verdict |
|---|---|---|---|---|
| Start | Do the two app strategies make money? | ORB + VWAP on 109 liquid names, 2024-26, 62,256 trades | -0.140R a trade; ORB alone -0.038R | No |
| **R1** | Are stops or exits the problem? | Wider stops, 5-min bars, partial profits, trailing stops, time exits | -0.043R (-5 bps) | No: exits aren't a lever |
| **R2** | Can filters skip the bad days? | 9 trend-day, market-alignment and confirmation filters | VWAP -0.13R at best; ORB -0.032R | No |
| **R3** | Does a different strategy work? | Trend pullback to VWAP, gap-and-go, gap fill | -0.033R [-0.066, +0.003] | No |
| **R4** | Can ML pick the good setups? | LightGBM scored on net R | Top 10%: +0.017R [-0.063, +0.107] | No: the "skill" was just preferring ORB to VWAP |
| **Top-k** | Does taking only the best 3 a day help? | Rank setups each day, take the top k | +0.037R [-0.078, +0.159] | No: ranking within a day adds nothing |
| **R6** | Do longer holds beat the costs? | Hold to the close; daily RSI(2) dips; 20-day breakouts | RSI(2) long: +0.072R [+0.031, +0.109], +63 bps | Close, but under +0.10R |
| **R6b** | Is RSI(2) real or just the market rising? | Same trades vs SPY over the same window, and 2016-23 | Excess over SPY +10.7 bps [-11, +32]; 2016-23 +7 bps | No: it was market drift |
| **R7** | Can ML *find* setups, not just grade them? | Model scanning every 30-minute slot | Test AUC 0.491 (a coin flip) | No |
| **R8** | More history, all of the S&P 500, sector tuning? | 2016-23 minute data, ~505 names a day, per-sector models and tuning, 306 configs | ORB -0.046R (-4.1 bps) on 2022-23 | No |
| **R9** | Trade only "stocks in play" (news, gaps, volume)? | SEC 8-K catalysts, gaps, relative volume, post-earnings drift, 25 configs | Drift +20 bps over SPY in 2016-21, reversed in 2022-23 | No |
| **R10** | Rank all 500 stocks daily, like quant funds? | 12 published signals, residual returns, 10-long / 10-short baskets | 5-day basket -0.7 bps a day in 2024-26 | No: signals real, profits not |
| **R11** | Do stocks that move together signal each other? | 8 signals at 5- and 21-day holds, plus a pairs test, dividends included | Pairs +0.5 bps a day in 2024-26 | No: no signal passed; pairs missed by one month |
| **R12** | Do index funds, or betting more on the strongest trades, work? | Published intraday momentum on QQQ, SPY and IWM; 1,974 filter pairs; a strength score | QQQ +2.3 bps a trade in 2024-26 [-2.5, +7.6] | A lead: positive in all three periods, recent part unproven |
| **R13** | Is it better to hold a loser than to sell it? | Four exit rules on dips, breakouts, random stocks and QQQ momentum; trend rules; 1986-2026 crash test | $10,000 became $17,478 with dips never sold at a loss; SPY made $41,498 | No: 99% wins, but the money gets stuck |
| **R14** | Can we tell by 10:00 which days QQQ momentum will pay? | 16 inputs known at 10:00 (gap, first half hour, VIX, events, breadth); a ridge score used as a filter and for sizing | Sizing +0.36 bps a day over every signal in 2022-26 [-1.47, +2.00]; the filter lost | No: the inputs predict how big the move is, not whether momentum pays |
| **R15** | What do our trades really cost? | 80,900 real bid and ask prices: a cost map of the S&P 500 and 11,186 of our own trades | Stocks cost 1.3-2.8x what we assumed intraday; QQQ about 1-2 bps, close to the assumed 1 | No result changes: ORB and VWAP lose more, QQQ momentum survives |

## The one picture that explains it

![Intraday setups: gross vs costs](img/chart_intraday_costs.png)

Across every intraday version we tried, the average trade earns about **0 bps before costs**: between -4 and +3.
The assumed cost was **3.4-6.2 bps** a trade; R15 measured **5-12 bps** with real prices. The loss *is* the cost. More data, more stocks, better filters and smarter
models moved the blue bars a little. None of them moved the blue bars past the orange ones.

## What each round taught us

- **R1, stops and exits.** Wider stops looked better in R only because a wider stop means a smaller position. Measured
  in bps, every variant made -1 to 0 bps before costs. Partial profits, trailing stops and time exits all came out the
  same as a plain stop.
- **R2, filters.** No filter lifted VWAP reversion's gross above about 0. Waiting for confirmation didn't fix entries
  that came too early.
- **R3, a new strategy.** Trend pullbacks lost slightly less, but still lost. Gaps showed nothing.
- **R4 and R7, machine learning.** The model's apparent skill came from preferring one strategy over the other, not
  from picking better trades within a strategy. When asked to find trades on its own, it scored like a coin flip. Its
  most important features were all about the *market* (SPY volatility, time of day), not about the stock.
- **R6 and R6b, longer holds.** Holding for days makes costs small (10 bps on a much bigger move), and RSI(2) dip
  buying netted +63 bps a trade. But SPY over the same windows made +40 bps, the stocks moved 1.24x the market, and
  the edge vanished on 2016-23 index data. It was a bull market, plus survivorship (we tested today's winners).
- **R8, the user's idea: the S&P 500, 10 years, sectors.** This round fixed survivorship with point-in-time
  membership: about 505 names a day, including later-delisted ones. ORB lost in **every** year:

  ![R8 ORB by year](img/chart_r8_orb_by_year.png)

  Per-sector models, sector features and each stock's own habits (its past breakout follow-through, range, beta,
  gap fills) added nothing. Tuning per sector over 297 combinations found that even each sector's *best* setting lost
  money on the years it was tuned on.
- **R9, stocks in play.** In-play names move a little more (+2.8 bps gross), but they also cost more to trade
  (6.2 bps), so the net was the same. Post-earnings drift is a real effect, about +20 bps over the market in 2016-21,
  but it reversed in 2022-23. Alpaca's free news only starts in April 2026, so SEC 8-K filing times stood in for news.
- **R10, the industry approach.** Instead of waiting for setups, score every S&P 500 stock every day on its
  *residual* move (the market and sector stripped out), and trade a balanced basket. **This is the first time the
  signals were real:** 13 of 43 survived strict testing. The best were same-time-of-day seasonality (IC +0.035),
  low beta and low volatility, 1-day reversal and 12-month momentum. Several held up out of sample. Turning them into
  money failed:

  ![R10 baskets](img/chart_r10_baskets.png)

  The intraday baskets trade 20 names in and out every day and pay 8-12 bps for 2-3 bps of edge. The multi-day
  baskets are long calm stocks and short jumpy ones, which made them bet against the market, and the market rose.
- **R11, linked stocks.** For each stock, find the 10 that move most like it, then bet that it catches up with them or
  follows them. **None of the 16 signal tests passed.** A stock that lags its peers does tend to catch up over five days,
  but too weakly to tell from luck. A classic pairs trade (buy the cheap one of two linked stocks, short the other) made
  about +0.5 bps a day after costs in each period. It still failed the bar we set in advance, because 14 of 24 months
  were positive in 2022-23 and it needed 15. It is also tiny: about 1.4% a year.

- **R12, index funds and strength.** Riding unusually large moves in QQQ made money in all three periods, because it costs
  far less to trade than single stocks. But one year (2018) made about a third of the profit, one day
  made most of the 2024-26 part, and five of seven other funds lost money with the same rules. Betting more on days when QQQ had
  already moved over 1% helped, but it multiplies losses too. For single stocks, the best filter pairs of 2016-21
  lost money afterwards, and the model's most confident picks were no better than the rest. This was a free search, so it
  counts for less than the pre-registered rounds.
  A hypothetical run through the app's model, risk and budget gates did not help: in 2022-26 a $100,000 account made about $930
  with the model gate and $6,211 without it, because the model skipped the few big days that make the profit.
- **R13, never selling at a loss.** The user's idea: hold a loser until it recovers. It wins 99% of closed trades, but more than half the money ends
  up stuck in stocks that haven't recovered, and it finished far behind simply owning the market. It beat selling only because it trades less.
  Testing only today's index members would have doubled the result, because the failures disappear.
- **R14, picking the momentum days in advance.** Can what is known at 10:00 (the gap, the first half hour, VIX, Fed and CPI days,
  how many stocks are up) tell which days QQQ momentum will pay? No input passed the test set in advance. They do say a little about
  how big the day's move will be, but big moves go both ways: trading only the flagged days lost money against taking every signal,
  and betting more on them made about the same.
- **R15, real trading costs.** Every earlier round assumed a cost. This one looked up the real bid and ask one second after each decision. A $10,000
  opening-range trade cost about $12 in 2024-26, not the assumed $4; a VWAP trade about $7, not $4; a QQQ trade about $1, as assumed. The first minutes after
  the open are the worst: a mid-size stock's gap is about 44 bps at 09:31 and 5 bps at 15:45. So the single-stock results above are, if anything, too kind.

## What we learned overall

1. **Costs decide intraday trading.** A few bps of slippage is bigger than the edge of any public intraday pattern on
   liquid US stocks.
2. **More data makes the answer more certain, not different.** Going from 109 names over 3 years to 505 names over
   10 years gave the same result with tighter error bars.
3. **A model that predicts winners isn't a model that makes money.** R8's models reached AUC 0.53, yet the net result
   was the same in every score decile.
4. **Check against the market.** Long-only results in 2024-26 looked great until we subtracted what SPY did over the
   same window.
5. **Real signals exist, but they are thin.** The published effects still exist in the S&P 500. The professional
   edge comes from executing them cheaply: lower costs, paid data (order books, auction imbalances) and scale. A free
   retail setup doesn't have those.

## What's left

- **One lead, not a result:** after R10, hedging the 5-day basket's market exposure with SPY made +11.8 bps a day
  in 2024-26 (Sharpe 1.22), but it lost 5.2 bps a day in 2022-23. It was chosen after seeing the data, so it would
  need its own pre-registered round.
- **A second, smaller lead:** R11's pairs trade was slightly positive in all three periods. Much of the 2016-21 gain came
  from a few days in 2020, so only new data can show whether it is real.
- **A third lead:** R12's intraday momentum on QQQ. It needs new data, not more tuning.
- **No research round has used the holdout**, so a future candidate can get one honest final test.
- **The forward test is running:** shadow-mode setups are scored every day in the Journal page, on data none of this
  research saw.
