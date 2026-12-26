"""R13 rules: hold instead of selling at a loss. Written and committed before any result was seen.

Question (from the user): is it better to hold a losing trade until it recovers than to sell it? And does any
holding strategy beat owning the market, starting from $10,000? Win rates mislead here, because a loser that is
still held never counts as a loss. Every figure below therefore marks open positions at their current price, and
the universe includes the companies that failed.

DATA. Point-in-time S&P 500 members, Alpaca daily bars with adjustment "all" (dividends and splits), 2016-01-04 to
2026-09-30, cached by R11. QQQ: the same bars, plus R12's minute bars. Nasdaq-100 index closes from FRED, 1986 on, without
dividends. Nothing on or after 2026-10-01 is requested, loaded or stored.
- Sessions are SPY's. A ticker's bars are cut into runs where more than MAX_GAP sessions are missing or R11's `seg`
  changes. Each run is its own instrument, so a reused ticker never joins two companies.
- Repairs: on R11's break days (plus MORE_BREAKS) prices before the day are multiplied by open / previous close; on NEUTRAL_DAYS by
  close / previous close; BAD_ROWS are dropped.
- A run that ends more than MAX_GAP sessions before the last session has ended. At the close of its last bar a holder gets the
  last close (merger), or nothing if it is in FAILED (bankruptcies and seizures, checked by hand). No cost is charged.
- A missing bar inside a run: nothing trades, and the last close is used for the value.

STOCK ACCOUNT. $10,000, at most 10 positions, no borrowing, fractional shares, cost c per side (0.0005, and 0.001 as the double-cost
run). Sessions are numbered from 0. The first decision is at the close of session 199, the first fill at the open of 200. Each session d:
 1. Open. Pending sales fill at open * (1 - c). Then free slots are filled from yesterday's ranked candidates, best first. A
    candidate held at yesterday's close is not eligible. It is skipped if it has no bar today or if open * (1 + c) <= stop or
    open <= stop, where stop = signal close - m * ATR14 (all exit rules use this skip, so the buys differ only through free
    slots). Money spent = min(account value at yesterday's close / 10, cash), costs included.
 2. During the day, `normal` only: if low <= stop, sell at min(open, stop) * (1 - c). On the entry day too.
 3. Close. Ended runs are cashed out. The exit signal is evaluated for each position (n = closes held, entry day counts as 1).
    A sale decided now is pending for the next session with a bar.
Entries (members only, decided at the close; indicators from strategies/daily_swing.prepare_daily, per run):
 - dip: close > SMA200 and RSI2 < 10; rank by lowest RSI2, ties by instrument order; m = 2.5; signal: close > SMA5 or n >= 10
 - breakout: close > highest close of the previous 20 bars; random rank; m = 2.0; signal: close < highest close since entry - 3 * ATR14,
   or n >= 40
 - random: any member with an ATR; random rank; m = 2.5; signal: n >= 5
 Random rank for draw s: numpy default_rng(s).random((sessions, instruments)), lowest first. 20 draws, daily returns averaged.
Exits:
 - normal: the stop, and sell at the next open after a signal
 - nostop: sell at the next open after a signal
 - never: from the first signal on, whenever close * (1 - c) > fill price paid (open * (1 + c)), try to sell at the next open; the sale only happens if
   open * (1 - c) >= the fill price paid, else keep holding
 - giveup: as never, but at n >= 252 sell at the next open whatever the price

QQQ MOMENTUM ACCOUNT. R12's noise-area trades that had moved more than 1% since the prior close, whole account per trade, 0.5 bp per side
(1 bp doubled), one account per clock offset, averaged over ten. A new trade needs a flat account.
 - normal: also a stop one typical day's move (14-day mean |open to close|) from the entry, filled at min(minute open, stop)
 - nostop: the strategy's own exit
 - never: a long that would lose at its exit is kept. It is sold at the first later minute whose high reaches the break-even price
   (costs included, dividends credited), at max(minute open, break-even). Shorts always use the strategy's exit
 - giveup: as never, but sold at the open of the 252nd session after the entry day

HOLDING STRATEGIES (whole account, same costs as QQQ momentum, first fill at the open of session 200):
 - hold-SPY, hold-QQQ
 - trend: QQQ from the next open while the close is above SMA200, otherwise cash
 - trend+momentum: the same, with the 1% momentum trades (own exits) on days that start in cash
 - dip-hold: QQQ with the dip entry and the `never` exit, whole account
CRASH TEST. hold, trend and dip-hold on Nasdaq-100 closes from 1986. Trades fill at the next close, 0.5 bp per side.

JUDGING. Periods 2016-21, 2022-23, 2024-26, from one continuous account. A stock rule or QQQ momentum rule passes if, after costs, its return
 (a) beats its own normal exit and the random entry with the same exit in both later periods (QQQ momentum: only the first part),
 (b) beats SPY in both later periods, with a 95% interval above zero for the mean daily lead over 2022-26 (months resampled),
 (c) has a worst drop no deeper than SPY's (a single account's drop, averaged over draws or clocks), and (d) still does (a) and (b) at double costs.
The holding strategies need (b)-(d) and must also beat hold-QQQ in both later periods, because QQQ beat SPY and just holding it would pass otherwise.
Extra runs, reported and logged but not judged: only stocks that are members on 2026-09-30 (survivorship), idle cash earning the 3-month
Treasury rate. 2022-26 was seen in earlier rounds, so a pass is a lead, not proof. 16 + 5 configurations, nothing tuned.

PREDICTION. `never` wins over 90% of its closed trades and does not beat SPY, because money is stuck in losers. The trend rule cuts the
worst drop and earns less than holding QQQ. No configuration passes.

AMENDMENT 1 (after the first unlogged run and the independent check). (i) A close equal to its average is not above it: floating-point
rounding had decided such ties, and one tie moved dip/giveup by about $3,000. (ii) That shows how much one dip account depends on luck, so
dip buying is also run with the dips taken in random order (20 draws, kind `shuffled`), reported and logged, not judged.
"""

from __future__ import annotations

from .exp_r11 import BAD_ROWS, EXTRA_BREAKS, NEUTRAL_DAYS
from .panel import KNOWN_BREAKS

CASH, SLOTS, FIRST = 10_000.0, 10, 200
COST_STOCK, COST_QQQ = 5e-4, 5e-5
MAX_GAP, DRAWS, GIVE_UP = 10, 20, 252
MOVE = 0.01
ENTRIES, EXITS = ("dip", "breakout", "random"), ("normal", "nostop", "never", "giveup")
STOP_ATR = {"dip": 2.5, "breakout": 2.0, "random": 2.5}
MAX_HOLD = {"dip": 10, "breakout": 40, "random": 5}
PERIODS = {"2016-21": ("2016-01-04", "2021-12-31"), "2022-23": ("2022-01-03", "2023-12-29"), "2024-26": ("2024-01-02", "2026-09-30")}
MORE_BREAKS = frozenset({("CNX", "2017-11-29"), ("SW", "2016-05-16")})  # spin-off and share exchange, seen after the names left or joined
BREAKS = frozenset(KNOWN_BREAKS) | EXTRA_BREAKS | MORE_BREAKS
FAILED = frozenset({  # (ticker, last bar of the run): shareholders were wiped out
    ("SIVB", "2023-03-09"), ("SBNY", "2023-03-10"), ("FRC", "2023-04-28"), ("BBBY", "2023-05-02"), ("CHK", "2020-06-26"),
    ("EXE", "2020-06-26"), ("ESV", "2020-08-14"), ("ENDP", "2022-08-25"), ("DO", "2020-04-24"), ("FTR", "2020-04-23"), ("MNK", "2020-10-09"),
})
__all__ = ["BAD_ROWS", "NEUTRAL_DAYS"]
