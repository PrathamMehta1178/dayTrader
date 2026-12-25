"""R11: linked stocks, 5- and 21-session holds, market-hedged baskets, plus one classic pairs test.

PRE-REGISTRATION (2026-12-25). Committed before any R11 result: no IC, no backtest and no pair
return was computed before this file and the RESEARCH.md summary were committed. This docstring is
the full specification; an independent re-implementation is written from it alone.

QUESTION
Do stocks that move together signal each other? Correlation today says nothing about tomorrow. It
is a signal only if a stock that drifts from its linked peers comes back (gap closes), or if the
peers move first and the stock follows (lead-lag). R11 tests both, held for days so that costs are
small, and with the market exposure removed (R10's multi-day baskets were short the market).

PERIODS (a decision day belongs to a period only if its whole target window does)
- Discovery    2016-01-04 .. 2021-12-31: every choice. Baskets start 2017-02-01 (warm-up before).
- Check        2022-01-03 .. 2023-12-29: frozen, one look.
- Confirmation 2024-01-02 .. 2026-09-30: frozen, one look, run ONLY for a config whose check net > 0.
- Holdout      2026-10-01 onward: never loaded. There is no --final in R11.
Check and confirmation were seen by R8-R10 for related signals, so a pass is a strong lead and not
proof. If something passes, R11 stops and reports; what happens next is the user's decision.

DATA
- Universe: point-in-time S&P 500 (universe_sp500), sector = today's GICS sector.
- Prices: the R10 snapshot (panel.py) after repair_breaks. Entry and exit price = snapshot `close`;
  decision price = `p1555`. A 13:00 close has no p1555, so no decision that day (score NaN: the
  basket holds its positions).
- Dividends: daily bars with Alpaca adjustment "all" and "split" (asof inside membership).
  f_d = close_all / close_split; its daily ratio f_d / f_{d-1} is set to 1 when it is within 5e-4
  of 1 (price rounding). The cumulated factor, 1 on the first day, multiplies every snapshot price
  column (SPY too). Missing daily bars: ratio 1. "TR" below means these prices.
- beta_d = panel.rolling_beta of TR close-to-close returns vs SPY (60 sessions before d, >= 40 obs).
- Earnings: EDGAR 8-K Item 2.02 via r10.load_earnings. No EDGAR file = treated as no news.

NOTATION on decision day d
- x_n[j]  = (p1555_d / close_{d-n} - 1)[j] - beta_d[j] * (the same for SPY).
- u_d[j]  = daily TR close-to-close return - beta_d[j] * SPY's.
- rank    = panel.rank_cs among that day's members, in [-0.5, 0.5].

PEERS
- Formation days F: the first session of every calendar month with at least 252 earlier sessions.
  Used for decision days from F until the day before the next formation day.
- Candidates: names that are members on F with >= 200 finite u in sessions F-252 .. F-1.
- Pearson correlation of u over pairwise-finite sessions in that window (>= 200 common, else none).
- Peers of j: the 10 candidates with the highest correlation, excluding j and excluding any with
  correlation >= 0.95 (two share classes of one company). Ties: lower column index first.
- peer(x)[j] = plain mean of x over j's peers with finite x; NaN if fewer than 5. A name that was
  not a candidate at F has no peers (NaN) until the next formation.

SIGNALS (signed: a higher value predicts a higher forward residual return)
1 peergap5         -(x_5 - peer(x_5))
2 peergap21        -(x_21 - peer(x_21))
3 peergap5_nonews  rank of peergap5, then set to 0 (neutral) where the name has an earnings filing
                   accepted before 15:55 on d whose first post-filing close is one of sessions d-4..d
4 peerlead1        residual of a same-day cross-sectional OLS (intercept, members) of peer(x_1) on x_1
5 peerlead5        the same with x_5
6 peermom21        peer(x_21)
7 pcagap           minus the Avellaneda & Lee (2010) s-score. At each F: names that are members with
                   >= 240 finite TR returns in F-252..F-1; standardise (missing = 0 after
                   standardising); top 15 eigenvectors of the correlation matrix; factor return
                   k,t = sum_i v_ki / sd_i * r_i,t (missing r = 0). On day d: OLS with intercept of
                   the name's 60 returns (sessions d-59..d, day d = close_{d-1} to p1555) on the
                   factor returns over the same windows; X = cumulated residuals; AR(1)
                   X_{t+1} = a + b X_t + z; m = a/(1-b); s_eq = sd(z)/sqrt(1-b^2);
                   s = (X_60 - m)/s_eq. Unless 0 < b < exp(-1/30) (mean reversion faster than 30
                   sessions), the raw signal is 0 (neutral). All 60 returns must be finite, else NaN.
8 rev5d            signals.rev5d (sector-relative residual reversal, R10): the CONTROL.

HORIZONS h in {d5: 5, d21: 21} sessions. Target = residual (panel.residual: beta, SPY and
leave-one-out sector mean) of TR close_{d+h} / close_d - 1. 8 x 2 = 16 cells.

STEP A (discovery): daily Spearman IC (r10.daily_ic, >= 100 names), Newey-West t with h + 5 lags,
one-sided p in the registered direction, Holm over 16 cells. Survives if Holm p < 0.05.
No survivor in either horizon: the basket track stops. The pairs test runs regardless.

STEP B, do the links matter? For each surviving cell of signals 1-6: replace the peers by 10 random
same-sector members (drawn at each formation, 100 draws, seed 11) and recompute the mean discovery
IC. The cell continues only if its IC is above the 95th percentile of the draws. Cells 7 and 8 do
not use peers and pass straight through.

STEP C, combine (per horizon): mean of the continuing cells' ranks (a missing rank counts as 0,
at least one must be finite), re-ranked. No fitting.

STEP D, basket (discovery)
- score = residual of a same-day OLS (intercept) of the composite rank on rank(beta_d).
- portfolio.rolling_basket: $1 long + $1 short per $1 of capital, k names a side at 1/k each,
  re-decided daily at the close, sector cap 20% of k per side. A held name stays while its rank is
  in the top (long) / bottom (short) `band`; free slots are filled best-first.
- Configs per horizon: k in {25, 50} x band in {0.20, 0.40} = 4. Highest discovery net Sharpe is
  frozen: at most one basket per horizon.
- Costs: DEFAULT_COST slippage with atr_close on every entry and exit, 0.5%/yr borrow on shorts,
  remaining net beta hedged in SPY daily at 1 bp a side on the change in hedge (r10.hedged's rule).
- Missing closes: a position is marked at its last traded price (forward fill). Exception, against
  survivorship: SIVB, SBNY and FRC lose 100% on the first session after their last bar.

PAIRS (one config, judged on its own)
- At each F: same-sector pairs of candidates, correlation as for peers and < 0.95; the 100 highest.
- z_d = (log(p1555_a / p1555_b) - mean) / sd, mean and sd of log(close_a / close_b) over F-252..F-1.
- Open at the close of d when |z_d| >= 2 and the pair is flat: long the cheap name, short the other.
  Close at the close of the first later day when z has crossed 0, or after 21 sessions, or on the
  last session before the next F. After a 21-session exit a pair must first return to |z| < 2.
- Each pair gets 1/100 of $1 long + $1 short, whether or not it is open. Same slippage and borrow.
  No SPY hedge (each pair is dollar-neutral).

PASS BAR (each final basket and the pairs config; all must hold)
- confirmation net Sharpe >= 1.0 and its monthly block-bootstrap 95% CI lower bound > 0
- net > 0 in check AND confirmation, at 1x and at 2x costs
- >= 60% of months positive in check AND in confirmation
- deflated Sharpe probability > 0.95 on confirmation; N = every discovery basket config + 1 (pairs),
  variance of those configs' discovery daily Sharpes
- |slope of net daily returns on SPY daily returns| <= 0.1 in confirmation
Otherwise: no edge, stop.

SANITY CHECKS (a failure stops the round until it is explained)
- Scrambling all data after day d leaves every signal up to d unchanged.
- A planted lead-lag / gap closing is found in synthetic data; pure noise is not.
- Permuting names within each day gives |mean IC| < 0.002 for every surviving cell.
- On R10's data (no dividends) rev5d at d5 reproduces R10's discovery IC +0.0140 (+-0.0002).
- An independent implementation of peergap5 and of one validation basket (score = beta-neutral
  peergap5, k 50, band 0.20, discovery) agrees: IC within 0.001, gross and net within 0.1 bps a day.
  The validation basket is not a candidate and selects nothing.
- Any net Sharpe above 2 is treated as a bug until explained.

PREDICTIONS (written before any run)
- Step A: 2-4 of 16 cells survive, mostly reversal (peergap5, pcagap, rev5d), IC +0.01..+0.02.
  Lead-lag cells (4-6) are ~0 in large caps.
- Step B: linked peers add little over random same-sector peers.
- Step D/E: gross 2-5 bps a day against about 2 bps of costs. Pairs: about 0 after costs.
- Nothing passes.

AMENDMENT 1 (2026-12-25, after the code was tested on synthetic data and before any R11 result; the
signals, configs and pass bar are unchanged)
- Label shuffle: one permutation's mean IC has a sampling error of about 0.0013 (500 names, 1,250
  days), so the registered |IC| < 0.002 on ONE permutation fails by luck about 12% of the time per
  cell. It is replaced by the mean of 20 permutations with the tighter limit 0.001 (~3.5 errors).
- Points the text left open, fixed as implemented: peers that leave the index after F still count
  while they have prices; random peers are drawn from all same-sector members on F; peergap5_nonews
  stays NaN where peergap5 is NaN; a held name without a score leaves at its last traded price; the
  100% loss is a gain for a short; legs are rebalanced daily to 1/k at no cost, as in R10; pairs start
  2017-02-01 like the baskets, open nothing on the last session of a formation or period, and cannot
  reopen on the day they exit.

AMENDMENT 2 (2026-12-25, after the price-data audit and before any R11 step ran; only the no-dividend
validation run of peergap5 existed). The snapshot holds false one-day jumps where Alpaca recorded a
spin-off, split-off or change of company behind a ticker wrongly. Each entry of EXTRA_BREAKS is such
a corporate event, not picked by any signal or return forecast. It is repaired with the rule R10 used
for AA, DD and EVHC: the overnight gap (open / prior close) becomes zero and the intraday move stays.
On NEUTRAL_DAYS the dividend factor itself is wrong (a double-booked or unexplained distribution);
the close-to-close total return of that day is set to zero; the same for ARNC 2020-04-01, whose first
prints belong to the pre-split company. BAD_ROWS (a day of bad prints) counts as a missing day.
Found by the data audit plus a scan of member days for overnight gaps above 18% against the market and
one-day spikes above 12% that reverse; smaller false moves may remain. The R10 reproduction and the
independent comparison (both without dividends) keep R10's original data.
"""

from __future__ import annotations

DISCOVERY = ("2016-01-04", "2021-12-31")
CHECK = ("2022-01-03", "2023-12-29")
CONFIRM = ("2024-01-02", "2026-09-30")
PERIODS = {"discovery": DISCOVERY, "check": CHECK, "confirm": CONFIRM}
BASKET_START = "2017-02-01"

HORIZONS = {"d5": 5, "d21": 21}
PEER_SIGNALS = ("peergap5", "peergap21", "peergap5_nonews", "peerlead1", "peerlead5", "peermom21")
SIGNALS = (*PEER_SIGNALS, "pcagap", "rev5d")
N_CELLS = 16

N_PEERS, MIN_PEERS = 10, 5
FORM_WINDOW, FORM_MIN_OBS, DUPLICATE_CORR = 252, 200, 0.95
PCA_FACTORS, PCA_MIN_OBS, PCA_WINDOW, PCA_MAX_DAYS = 15, 240, 60, 30
NEWS_SESSIONS = 5
DIV_TOL = 5e-4

# Amendment 2: (ticker, first session at the new price level)
EXTRA_BREAKS = frozenset({
    ("UA", "2016-04-08"), ("WRK", "2016-05-16"), ("CCE", "2016-05-31"), ("JCI", "2016-10-31"),
    ("YUM", "2016-11-01"), ("CAG", "2016-11-10"),
    ("UA", "2016-12-07"), ("UAA", "2016-12-07"), ("UA.C", "2016-12-07"),
    ("XRX", "2017-01-03"), ("TGNA", "2017-06-01"), ("APTV", "2017-12-05"), ("DLPH", "2017-12-05"),
    ("PNR", "2018-05-01"), ("WYN", "2018-06-01"), ("EQT", "2018-11-13"),
    ("FOX", "2019-03-19"), ("FOXA", "2019-03-19"), ("TFCF", "2019-03-19"), ("TFCFA", "2019-03-19"),
    ("DWDP", "2019-06-03"), ("DD", "2019-06-03"), ("IR", "2020-01-02"),
    ("RTX", "2020-04-03"), ("UTX", "2020-04-03"), ("AIV", "2020-12-15"),
})
NEUTRAL_DAYS = frozenset({("ARNC", "2020-04-01"), ("AIV", "2020-11-03"), ("TDG", "2025-09-02")})
BAD_ROWS = frozenset({("JWN", "2018-03-26")})  # prints at 64 with the stock trading at 47

MIN_NAMES = 100
HOLM_ALPHA = 0.05
RANDOM_DRAWS, RANDOM_SEED, RANDOM_PCT = 100, 11, 95

BASKET_K = (25, 50)
BASKET_BANDS = (0.20, 0.40)
SECTOR_CAP_SHARE = 0.20
BORROW_BPS_YEAR = 50.0
HEDGE_BPS_SIDE = 1.0
TOTAL_LOSS = ("SIVB", "SBNY", "FRC")

N_PAIRS, PAIR_OPEN_Z, PAIR_MAX_DAYS = 100, 2.0, 21

PASS_SHARPE, PASS_MONTHS, PASS_DSR, PASS_BETA = 1.0, 0.60, 0.95, 0.10


def cells() -> list[tuple[str, str]]:
    """Every (signal, horizon) cell of step A, in a fixed order."""
    return [(s, h) for h in HORIZONS for s in SIGNALS]


def passes(check: dict, confirm: dict, dsr: float, beta: float) -> tuple[bool, list[str]]:
    """The pre-registered bar. `check` / `confirm` come from portfolio.describe. Returns (pass, reasons)."""
    why = []
    if not confirm["sharpe"] >= PASS_SHARPE:
        why.append(f"confirm Sharpe {confirm['sharpe']:.2f} < {PASS_SHARPE}")
    if not confirm["sharpe_lo"] > 0:
        why.append("confirm Sharpe CI includes 0")
    for name, s in (("check", check), ("confirm", confirm)):
        if not s["net_bps"] > 0:
            why.append(f"{name} net {s['net_bps']:+.2f} bps <= 0")
        if not s["net2x_bps"] > 0:
            why.append(f"{name} net at 2x costs {s['net2x_bps']:+.2f} bps <= 0")
        if not s["months_pos"] >= PASS_MONTHS:
            why.append(f"{name} months positive {s['months_pos']:.0%} < {PASS_MONTHS:.0%}")
    if not dsr > PASS_DSR:
        why.append(f"deflated Sharpe prob {dsr:.2f} <= {PASS_DSR}")
    if not abs(beta) <= PASS_BETA:
        why.append(f"net beta {beta:+.2f} outside +-{PASS_BETA}")
    return (not why), why
