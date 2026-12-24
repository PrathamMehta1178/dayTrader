"""R10: cross-sectional residual signals + a dollar-neutral daily basket. GitHub issue #75.

PRE-REGISTRATION (2026-12-24, committed before any R10 result: no IC, no backtest was computed
before this file and the RESEARCH.md pre-registration were committed).

QUESTION
Every track so far (R1-R9) was setup-first: a pattern fires on one stock and we ask whether it
works. None earned money after costs. R10 is forecast-first, the way quant funds work: score
every point-in-time S&P 500 member at fixed decision times, predict its RESIDUAL return (market
and sector removed), combine many weak published signals, and trade a dollar-neutral basket
(10 long, 10 short, equal weight). Does that earn money after costs out of sample?

PERIODS (strict; a decision day belongs to a period only if its whole target window does)
- Discovery    2016-01-04 .. 2021-12-31: signal tests, combining, hold band. Tuning only here.
- Check        2022-01-03 .. 2023-12-29: frozen.
- Confirmation 2024-01-02 .. 2026-09-30: frozen; only the frozen final baskets run here.
- Holdout      2026-10-01 onward: NEVER loaded (research/panel.py refuses it). There is no
  --final in R10. If a basket passes, R10 stops and reports; the holdout decision is the main
  session's.

DATA (research/panel.py)
- Universe: point-in-time S&P 500 (research/universe_sp500.py), sector = today's GICS sector.
  A name enters a day's cross-section only if it was a member that day.
- Snapshot: one row per (symbol, session) from the 2016-2023 minute archive and the 2024-01-02
  .. 2026-09-30 dev cache (read-only, nothing downloaded): prices at 09:45/09:46/10:00/every
  half hour/15:30/15:31/15:55 and the close, volumes, high/low, 1-minute ATR% by time window.
- EDGAR 8-K Item 2.02 acceptance times (data/edgar.py, generic User-Agent) for every member
  whose ticker maps to today's SEC ticker list with a matching company name; reused tickers
  (APC, BBT, LB, POM, SATS, SE, STI, TE) are excluded. Coverage is reported.
- beta: 60 prior sessions of daily returns vs SPY, strictly before the day (>= 40 obs).
- residual return over any window = r - beta * r_SPY(same window) - leave-one-out
  equal-weight sector mean of (r - beta * r_SPY) among that day's members.

DECISION TIMES, ENTRIES AND TARGETS (forward residual returns)
- i0945: decide with prices up to 09:45, enter at the 09:45 bar's close (p0946), exit 15:55.
- i1530: decide with prices up to 15:30, enter at p1531, exit 15:55.
- d1:    decide with prices up to 15:55, enter at the official close, exit at the next close.
- d5:    same decision and entry as d1, target = close 5 sessions later.
  (The close decision uses 15:55 prices so that the entry price is never inside a signal.)
  13:00 early-close days have no 15:30 decision and no 15:55 exit (dropped for i0945 / i1530).

SIGNALS (research/signals.py). Each is ranked into [-0.5, 0.5] within the day and signed so
that + predicts a higher residual return. The registered sign is part of the hypothesis.
"""

from __future__ import annotations

from dataclasses import dataclass

# name: (description, horizons where it is tested)
INTRA = ("i0945", "i1530")
ALL_H = ("i0945", "i1530", "d1", "d5")
DAILY = ("d1", "d5")
SIGNALS: dict[str, tuple[str, tuple[str, ...]]] = {
    "rev1d": ("minus residual return prior close -> decision price (short-term reversal)", ALL_H),
    "rev5d": ("minus residual return close 5 sessions ago -> decision price", ALL_H),
    "secrev1d": ("minus (return - LOO sector mean), prior close -> decision price, no beta (Da, Liu & Schaumburg 2014)", ALL_H),
    "imom": ("residual return prior close -> 10:00 predicts 15:30-15:55 (Gao, Han, Li & Zhou 2018)", ("i1530",)),
    "seas": ("mean residual return of the target's own intraday window over the prior 20 sessions (Heston, Korajczyk & Sadka 2010)", INTRA),
    "tow": ("mean intraday minus mean overnight return, prior 20 sessions (Lou, Polk & Skouras 2019)", ALL_H),
    "mom12_1": ("close d-21 / close d-252 - 1 (Jegadeesh & Titman 1993)", ALL_H),
    "indmom": ("sector equal-weight 6-month return (Moskowitz & Grinblatt 1999)", ALL_H),
    "lowvol": ("minus std of daily returns, prior 60 sessions (Ang et al. 2006; Blitz & van Vliet 2007)", ALL_H),
    "lowbeta": ("minus 60-session beta (Frazzini & Pedersen 2014)", ALL_H),
    "pead": ("beta-adjusted reaction to the latest 8-K Item 2.02, live 20 sessions, 0 otherwise (Bernard & Thomas 1989)", ALL_H),
    "abvol": ("log volume so far today / mean of the same window over the prior 20 sessions (Gervais, Kaniel & Mingelgrin 2001)", ALL_H),
}
HORIZON_DECISION = {"i0945": "0945", "i1530": "1530", "d1": "close", "d5": "close"}
HORIZON_DAYS = {"i0945": 0, "i1530": 0, "d1": 1, "d5": 5}


def cells() -> list[tuple[str, str]]:
    """Every (signal, horizon) cell of step A, in a fixed order. 43 cells."""
    return [(s, h) for h in ALL_H for s, (_, hs) in SIGNALS.items() if h in hs]


N_CELLS = 43

__doc__ += """
    rev1d, rev5d, secrev1d, tow, mom12_1, indmom, lowvol, lowbeta, pead, abvol: all 4 horizons
    imom: i1530 only; seas: i0945 and i1530 only            -> 43 (signal, horizon) cells
  Note on indmom: the residual target removes the sector mean, so a signal that is constant
  within a sector has ~0 IC by construction. It is kept (it was in the issue) and predicted ~0.

STEP A, single signals (discovery only)
- Daily Spearman IC between the signal rank and the residual target over that day's members
  (days with >= 100 names). Mean IC, Newey-West t-stat (lags = horizon days + 5), share of
  months with a positive mean IC, decile spread (mean target of the top decile minus the
  bottom decile, bps).
- One-sided p (registered direction) from the NW t, Holm-adjusted over all 43 cells.
  A cell SURVIVES if its Holm p < 0.05.

STEP B, combining (per horizon)
- (a) equal-weight composite: mean of the surviving cells' ranks for that horizon, re-ranked.
  Frozen. A horizon with no survivor has no (a).
- (b) ridge on the ranks of ALL the horizon's signals (missing rank = 0), target = the day's rank
  of the residual target, no intercept, alpha = 0.001 x training rows. Walk-forward: one model
  per calendar year, trained on every decision day from 2016-01-04 up to the year start minus
  an embargo of (horizon days + 1) sessions. Discovery OOS years 2018-2021 (for the hold band),
  check 2022-2023, confirmation 2024-2026.
- Reported: OOS (check) mean daily IC of (a) and (b). (b) is KEPT for a horizon only if its
  check IC beats (a)'s (or, without (a), is > 0). This choice is one extra look at check,
  stated as such. Otherwise (a) is kept. If neither, the horizon uses (b) and is flagged.

STEP C, basket backtest (research/portfolio.py)
- Each decision: long the top 10, short the bottom 10 by the kept score, equal weight,
  dollar-neutral ($1 long + $1 short per $1 of capital), at most 3 names per sector per side.
- Intraday baskets (i0945, i1530) open at the entry price and close at 15:55 every day.
- d1 and d5 baskets trade at the close and roll daily. Hold band: a held name stays while its
  rank stays in the top (long) / bottom (short) band; free slots are filled best-first.
  Band chosen on discovery from {10, 20, 30}% by the highest discovery net Sharpe.
  Costs are paid on turnover only (entries and exits).
- Costs: costs.DEFAULT_COST.slippage_bps(atr) on every leg's entry and exit, with the 1-min
  ATR% of the trade's time window (09:30-09:44 for 09:46 entries, 15:00-15:29 for 15:31, the
  last 30 minutes for 15:55 exits and closes), plus short borrow 0.5%/yr on the short notional
  for every session a short is held (intraday shorts too, conservative).
- Raw (not residual) returns are what the basket earns; that is what is reported.
- Basket configs tried: 2 intraday + 2 x 3 bands = 8 (N for the deflated Sharpe).
- Report per basket and period: gross / cost / net bps a day, annualised net Sharpe with a
  monthly block-bootstrap 95% CI, max drawdown, turnover, share of months positive, per year,
  net at 2x costs, deflated Sharpe probability (Bailey & Lopez de Prado 2014; N = 8, variance of
  the 8 discovery Sharpes).

PASS BAR (per final basket; all must hold)
- confirmation net Sharpe >= 1.0 with the CI lower bound > 0
- net positive in check AND in confirmation
- >= 60% of months positive in check AND in confirmation
- net positive at 2x costs in check AND in confirmation
- deflated Sharpe probability > 0.95 (confirmation)
Otherwise: no edge, stop.

PREDICTIONS (written before any run)
- Step A: 2-6 survivors, mostly short-term reversal (rev1d / secrev1d / rev5d) at d1 / d5 with
  mean IC +0.01..+0.03; intraday cells mostly fail (IC < 0.01); imom and seas at i1530 IC
  +0.00..+0.02; indmom ~0 by construction; mom12_1, lowvol, lowbeta, tow, pead, abvol |IC| < 0.01.
- Step B: (b) does not beat (a) by more than 0.005 IC on check.
- Step C: gross a few bps a day for d1 reversal (+3..+10), costs 4-8 bps a day (turnover
  > 50% a day); intraday baskets lose (>= 8 bps a day in costs vs a gross of 0..+5).
  No basket passes; the best confirmation net Sharpe is below 1.0.
"""

DISCOVERY = ("2016-01-04", "2021-12-31")
CHECK = ("2022-01-03", "2023-12-29")
CONFIRM = ("2024-01-02", "2026-09-30")
PERIODS = {"discovery": DISCOVERY, "check": CHECK, "confirm": CONFIRM}
MIN_NAMES = 100
HOLM_ALPHA = 0.05
RIDGE_ALPHA_PER_ROW = 0.001
DISCOVERY_OOS_YEARS = (2018, 2019, 2020, 2021)
BANDS = (0.10, 0.20, 0.30)
K = 10
SECTOR_CAP = 3
BORROW_BPS_YEAR = 50.0
N_BASKET_CONFIGS = 2 + 2 * len(BANDS)


@dataclass(frozen=True)
class PassBar:
    sharpe_min: float = 1.0
    months_min: float = 0.60
    dsr_min: float = 0.95


PASS = PassBar()


def passes(check: dict, confirm: dict, dsr: float) -> tuple[bool, list[str]]:
    """The pre-registered bar for one final basket. Returns (pass, reasons it failed)."""
    why = []
    if not (confirm["sharpe"] >= PASS.sharpe_min):
        why.append(f"confirm Sharpe {confirm['sharpe']:.2f} < {PASS.sharpe_min}")
    if not (confirm["sharpe_lo"] > 0):
        why.append("confirm Sharpe CI includes 0")
    for name, d in (("check", check), ("confirm", confirm)):
        if not (d["net_bps"] > 0):
            why.append(f"{name} net {d['net_bps']:+.2f} bps <= 0")
        if not (d["months_pos"] >= PASS.months_min):
            why.append(f"{name} months positive {d['months_pos']:.0%} < 60%")
        if not (d["net2x_bps"] > 0):
            why.append(f"{name} net at 2x costs {d['net2x_bps']:+.2f} bps <= 0")
    if not (dsr > PASS.dsr_min):
        why.append(f"deflated Sharpe prob {dsr:.2f} <= {PASS.dsr_min}")
    return (not why), why
