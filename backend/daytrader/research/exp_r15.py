"""R15: what do our trades really cost? Measured bid and ask prices against the assumed cost model.

Source: the user's requirements document of 2026-12-28 (B2, E1-E3). Rules written 2026-12-29, before the download.

SEEN BEFORE THESE RULES: quotes for AAPL, TAP, WYNN, DXC, QQQ and SPY at a few times on seven days (79 requests), and TAP, AAPL, QQQ and WYNN sizes in
2025-26 (about 20). At 10:00 the full bid-ask gap was 1-2 bps for AAPL and 5-32 bps for the other three stocks.

DATA. Alpaca historical SIP quotes (national best bid and offer), 2016-01-04 to 2026-09-30. Nothing later can be requested. One lookup = the last quote at or
before time T, looking back at most 5 minutes. A lookup is UNUSABLE if there is no quote, a side is zero, bid > ask, or the gap is over 1,000 bps (a
placeholder quote). Unusable lookups are counted, never dropped silently. Sizes are in units of 100 shares before 2025-11-03 and in shares from then on.

A. COST MAP. 40 full sessions, 10 of them from the tenth of sessions with the widest SPY daily range, the other 30 from the rest, both spread evenly over
time. On each session 100 point-in-time S&P 500 members, 10 from each tenth of average dollar volume over the previous 20 sessions, plus QQQ and SPY.
Eight times: 09:31, 09:35, 09:45, 10:00, 10:30, 12:00, 14:00, 15:45. Measure: the gap (ask - bid) / mid in bps = the cost of a round trip at that moment.

B. OUR TRADES. 120 random tickers from every S&P 500 member of 2016-2026, member days only. ORB and VWAP reversion with R8's stops, RSI(2) dips with R6's
rules on split-adjusted daily bars. From each strategy 1,000 trades per period at random (all, if fewer). QQQ momentum: every trade of R12's rules on one
clock (offset 0). This replaces the plan's "R6 trades", which cover 2024-26 only and today's survivors.
 - Market orders reach the market one second after the decision time T: a buy pays the ask of T + 1 s, a sale gets the bid of T + 1 s. That price replaces the
   bar price plus the assumed cost, so costs are counted once. Quotes are divided by the day's split factor (raw close / split-adjusted close).
 - T is the start of the entry minute; for time exits the end of the exit minute; for exits at 16:00 it is 15:59:55. Daily entries and exits "at the open"
   use 09:30:00 (a market order just after the open, not the opening auction) and, as a second version, 09:35:00.
 - Stop exits: T is the first trade in the stop minute at or beyond the stop. If none is found, the start of the minute.
 - Target exits are resting orders filled at the target at no cost, as in the old model. That is generous (see stage D of the plan, not part of this round).
 - If a needed quote is unusable, that fill uses the old model's price, and the share of such fills is reported.
 - An entry whose measured price is already beyond the stop or target is skipped, as in `simulate_fill`.
 - Reported too: no delay (quote at T), and the share of $10,000 orders larger than the quoted size.
Gross = the same trade at bar prices with no cost. Measured cost = gross - measured net. Old cost = gross - net under the old model
(ORB/VWAP max(2 bps, 10% of 1-min ATR) a side, dips 5 bps a side, QQQ 1 bp a round trip).

C. RETEST. The sample measures cost precisely, but too few trades to measure profit. So for each strategy and period:
 net = mean gross of ALL trades of the 120 tickers - k x mean measured cost of the sample, k = 1, 1.5, 2. The variance is the sum of both parts, each from
 resampling whole days (1,000 times), 95% range = +/- 1.96 standard errors. In bps and, for the strategies with a stop, in R (cost in R from the sample).
 A VERDICT CHANGES only if the k = 1 range is above zero in both 2022-23 and 2024-26. Nothing is tuned.
 Main table: the smallest gross edge a round trip needs, by dollar-volume group and time of day.

PREDICTION. QQQ and the largest stocks cost less than assumed; mid-size stocks in the first half hour cost more; ORB and VWAP still lose; no verdict changes.

LIMITS. $10,000 orders have no market impact here. Commissions, taxes and short-borrow fees are left out (shorts close the same day). 2022-26 was seen in earlier rounds.
"""

from __future__ import annotations

from datetime import date

START, END = date(2016, 1, 4), date(2026, 9, 30)
PERIODS = {
    "2016-21": (date(2016, 1, 4), date(2021, 12, 31)),
    "2022-23": (date(2022, 1, 3), date(2023, 12, 29)),
    "2024-26": (date(2024, 1, 2), date(2026, 9, 30)),
}
SIZE_IN_SHARES_FROM = date(2025, 11, 3)
MAX_GAP_BPS = 1000.0
LOOKBACK_S = 300
DELAY_S = 1
ORDER = 10_000.0
SEED = 15

MAP_CALM, MAP_WILD, MAP_STOCKS, MAP_FUNDS = 30, 10, 100, ("QQQ", "SPY")
MAP_TIMES = ("09:31", "09:35", "09:45", "10:00", "10:30", "12:00", "14:00", "15:45")

TICKERS, PER_PERIOD = 120, 1000
STRATEGIES = ("orb", "vwap_reversion", "dip", "qqq_momentum")
OLD_DAILY_BPS, OLD_QQQ_BPS = 5.0, 0.5  # a side
MULTIPLES = (1.0, 1.5, 2.0)
