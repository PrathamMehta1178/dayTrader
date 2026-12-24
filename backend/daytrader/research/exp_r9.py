"""R9: stocks in play (news / earnings catalysts, gaps, unusual volume). GitHub issue #73.

Question: discretionary day traders do not trade every liquid name every day; they trade the few
"in play" (a catalyst, a gap, unusual early volume). Every earlier track traded a fixed universe
all day and found no edge net of costs (R1-R7; R3's gap plays on all names found nothing). Does
restricting to in-play names change that?

PERIODS (strict)
- Discovery 2016-01-04 .. 2021-12-31: the whole grid is run here, and only here is anything chosen.
- Check 2022-01-03 .. 2023-12-29: the discovery pick, frozen.
- Confirmation (dev) 2024-01-02 .. 2026-09-30: the discovery pick, frozen; H1/H3 (minute bars).
- Holdout 2026-10-01 onward: never loaded. Nothing in R9 can trigger the one-time look; if a test
  passes confirmation, R9 stops and reports.

DATA (as of 2026-12-24) AND THE CALLS MADE
- Alpaca news (data/news.py) is cached for the universe, but the free API returns NOTHING before
  2026-04-29 (one source, fiscal.ai). It cannot mark catalysts in 2016-2025. It is used only for a
  diagnostic (H1c) on 2026-04-29 .. 2026-09-30 and for the earnings-headline precision check.
- Historical catalysts therefore come from SEC EDGAR (data/edgar.py): every 8-K with its exact
  acceptance time. "news" = any 8-K accepted in the 18 h before the decision (strictly before);
  "earnings" = an 8-K with Item 2.02 (results of operations) accepted after the prior session's
  16:00 ET close and before the decision. Sparser than a headline feed (no analyst notes, no
  rumours), consistent from 2016 on.
- Universe: the 109-name research_universe.json minus SPY/QQQ/IWM (106 stocks). R8's point-in-time
  S&P 500 module did not exist on origin/main or any branch when this was written; the code takes
  any symbol list. Survivorship (today's liquid names) applies to everything below.
- Minute bars exist only from 2023-11-15 (dev cache). R8 owns the 2016-2023 minute download; it is
  not available, so H2/H4 (daily bars) run on all three periods and H1/H3 (ORB on minute bars, and
  the first-5-minute relative volume they need) run on the dev period only, as pre-registered
  frozen configs with nothing tuned. inplay.minute_archive_loader() picks up R8's archive if it
  lands later; a pass on dev would still need that 2016-2023 minute check before any holdout talk.

SCANNER (research/inplay.py), per symbol and session, as of the decision time:
gap% (official open vs prior close, split-adjusted daily bars), ADR14 (mean (high-low)/close of the
prior 14 sessions), relvol5 (09:30-09:34 minute volume vs the same window, prior 20 sessions),
news_8k, earn_8k, news_alp, earn_alp. Score (fixed, not tuned):
    min(|gap|/ADR, 4) + log2(clip(relvol5, 0.25, 64)) + 0.5 * (news_8k >= 1) + 1.0 * earnings
The premarket-volume field is left out: it needs a second (extended-hours) bulk minute download.

COSTS: daily-bar trades pay 5 bps per side flat (research.daily.DAILY_COST) on entry and exit;
ORB pays the intraday model (max(2 bps, 10% of 1-min ATR) per side). Reported in R and in bps.

PRE-REGISTERED HYPOTHESES (2026-12-24, committed before any R9 run)
-------------------------------------------------------------------
H1 ORB on in-play names (dev, minute bars). ORB default entries with the R1 cost floor
   (WiderStops(ORB, StopParams(max_cost_r=0.05, target="scale"))), run on all 106 names
   (r9-orb-all, the "all names, same days" reference), then subsets by the 09:35 scan:
   H1a r9-h1-8k:      |gap| >= 2% AND news_8k >= 1 AND relvol5 >= 2 (the issue's rule)
   H1b r9-h1-gaprv:   |gap| >= 2% AND relvol5 >= 2 (no news requirement)
   H1c r9-h1-alpaca:  |gap| >= 2% AND Alpaca headline in 18 h AND relvol5 >= 2; 2026-04-29 ..
                      2026-09-30 only (diagnostic; far too few trades for a verdict)
   r9-h1-not:         the complement of H1b (comparison only)
   Prior: in-play names trend more, so ORB's breakout continuation should be stronger than on
   all names. Prediction: H1a/H1b net above r9-orb-all by +0.02..+0.08R but still below +0.10R;
   H1a has a few hundred trades at most.
H2 gap continuation vs fade (daily bars, all periods). Gap day, entry at the official open in the
   gap direction (cont) or against it (fade), stop 1 x ADR14 from the open, exit at the close.
   Grid: {cont, fade} x {news, no news (8-K in 18 h)} x {|gap| 2-4%, 4-8%, >= 8%} = 12 cells.
   Prior (the trader lore): gaps with news continue, gaps without news fade. Prediction: within
   +-10 bps net in most cells; news cells lean continuation, no-news cells lean fade; big no-news
   gaps the best fade. No cell clears the bar.
   Caveat: the gap is measured with the opening print we trade at (a market-on-open order is
   placed with the premarket-indicated gap). If the H2 pick passes check, a 09:31-bar entry is
   run on dev as an execution check (one extra config, counted below).
H3 top 3 in-play names a day (dev, minute bars): each day the 3 best scanner scores (no
   threshold; quiet days still have a top 3); ORB as in H1 on those names only; the first 3
   fillable trades of the day (r9-h3-top3), plus the portfolio backtest with
   BacktestConfig(max_trades_per_day=3, max_open_positions=3). Prediction: net between orb-all
   and H1b, CI including 0.
H4 post-earnings drift (daily bars, all periods). Earnings gap = earn_8k AND |gap| >= 2%; trade in
   the gap direction; entry at the gap day's close (MOC) or the next open; exit at the close 1, 2
   or 3 sessions after the gap day; 2.5 x ATR14 stop. Grid {moc, open} x {1, 2, 3} = 6 cells.
   Measured against SPY over the exact same window (r6b.add_market_returns, causal 250-day beta).
   Prior: post-earnings-announcement drift is documented but has decayed, and is weakest in
   mega-caps. Prediction: +5..+25 bps net per trade, beta-adjusted excess CI including 0.

SELECTION (discovery only) AND VERDICT RULES
- H2 and H4: among the cells with >= 300 discovery trades, the highest discovery net bps is THE
  pick (one per hypothesis); it runs frozen on check and confirmation; no other cell is run there.
- A hypothesis is a LEAD only if its pick passes the bar (r9.passes_bar: net >= +0.10R with the
  day-bootstrap CI above 0, the Bonferroni-adjusted lower bound above 0, >= 300 trades, >= 2/3 of
  months and every half-year positive) on discovery AND has net R > 0 with CI above 0 on check AND
  passes the bar on confirmation; for H4 (and H2) also beta-adjusted excess vs SPY with the week CI
  above 0 on confirmation.
- H1 / H3 (dev only): LEAD if H1a, H1b or H3 passes the bar on dev; even then R9 stops: the
  2016-2023 minute check (R8's archive) must come first.
- Otherwise: no edge. R9 then reports and stops (no second round of tuning).

CONFIGS COUNTED: 12 (H2) + 6 (H4) + 1 (orb-all) + 3 (H1a-c) + 1 (H1 complement) + 1 (H3) + 1
(H2 execution check, counted even if never run) = 25. The adjusted bar uses Bonferroni over 25.

RESULTS (2026-12-24, added after the runs; details in docs/RESEARCH.md "R9 summary")
H2: discovery pick cont/news/4-8%: +0.071R (+1.3 bps net); check +0.144R [+0.0003, +0.298] on 237
    trades (so the execution check ran); dev -0.066R (-19 bps); 09:31 entry on dev -0.015R (-7 bps).
H4: discovery pick open/3d: +0.039R [+0.007, +0.069], +40 bps, excess vs SPY +23 [+2.5, +43.5];
    check +0.001R (-19 bps); dev +0.018R (+19 bps), excess +22 [-9, +50].
H1: orb-all -0.037R (-4.7 bps); H1a -0.076R on 168 trades; H1b -0.044R (-3.4 bps; gross +2.8 vs
    cost 6.2); H1c +0.071R on 53 trades. H3 -0.068R (-9.5 bps).
No adjusted lower bound above 0 anywhere. Verdict by the rules above: NO EDGE. No holdout look.
Bug fix after the first run (does not change any pick): sessions with zero ADR are skipped in H2
(one SMCI row in its 2018-20 OTC period had a zero stop and infinite R; two unpicked cells re-run).
"""

from __future__ import annotations

from datetime import date

import pandas as pd

from .experiments import Experiment, register

PERIODS = {
    "discovery": (date(2016, 1, 4), date(2021, 12, 31)),
    "check": (date(2022, 1, 3), date(2023, 12, 29)),
    "confirm": (date(2024, 1, 2), date(2026, 9, 30)),
}
SHORT = {"discovery": "disc", "check": "check", "confirm": "dev"}
BUCKETS = {"g2-4": (2.0, 4.0), "g4-8": (4.0, 8.0), "g8+": (8.0, None)}
H2_CELLS = {f"h2-{m}-{n}-{b}": (m, n, BUCKETS[b]) for m in ("cont", "fade") for n in ("news", "nonews") for b in BUCKETS}
H4_CELLS = {f"h4-{e}-{h}d": (e, h) for e in ("moc", "open") for h in (1, 2, 3)}
N_CONFIGS = 25
MIN_TRADES = 300
ALPACA_START = date(2026, 4, 29)


def exp_name(key: str, period: str) -> str:
    return f"r9-{key}-{SHORT[period]}"


def select(results: dict[str, dict], cells) -> str | None:
    """THE discovery pick: highest net bps among cells with >= MIN_TRADES trades."""
    ok = [(k, results[k]["net_bps"]["avg"]) for k in cells if results.get(k, {}).get("trades", 0) >= MIN_TRADES]
    return max(ok, key=lambda x: x[1])[0] if ok else None


def _gap_builder(mode, news, bucket):
    def build(e, workers: int = 1, progress=None):
        from .r9 import gap_dataset

        return gap_dataset(mode, news, bucket, e.start, e.end)

    return build


def _pead_builder(entry, hold):
    def build(e, workers: int = 1, progress=None):
        from .r9 import pead_dataset

        return pead_dataset(entry, hold, e.start, e.end)

    return build


for _period, (_s, _e) in PERIODS.items():
    for _k, (_m, _n, _b) in H2_CELLS.items():
        register(Experiment(
            exp_name(_k, _period),
            f"R9 H2 {_period}: gap {_m}, {_n}, |gap| {_b[0]}-{_b[1] or 'inf'}%, open entry, 1 ADR stop, MOC exit",
            start=_s, end=_e, builder=_gap_builder(_m, _n, _b), tags=["r9", "daily", "h2"],
        ))
    for _k, (_en, _h) in H4_CELLS.items():
        register(Experiment(
            exp_name(_k, _period),
            f"R9 H4 {_period}: post-earnings drift, {_en} entry, exit close +{_h}d, 2.5 ATR stop",
            start=_s, end=_e, builder=_pead_builder(_en, _h), tags=["r9", "daily", "h4"],
        ))


# ---------------------------------------------------------------------------------------------
# Minute-bar experiments (dev only): H1, H3
# ---------------------------------------------------------------------------------------------
ORB_ALL = "r9-orb-all"
H3_NAME = "r9-h3-top3"
DEV = PERIODS["confirm"]


def _orb_all_builder(e, workers: int = 2, progress=None):
    from .r9 import candidate_symbols, orb_dataset

    return orb_dataset(e.start, e.end, candidate_symbols(), workers=workers, progress=progress)


def _orb_joined(workers: int = 2) -> pd.DataFrame:
    from .experiments import REGISTRY, load_or_build
    from .r9 import join_scan, load_scan

    return join_scan(load_or_build(REGISTRY[ORB_ALL], workers=workers), load_scan("935"))


def _subset_builder(news: str | None, complement: bool = False, start: date | None = None):
    def build(e, workers: int = 2, progress=None):
        from .r9 import inplay_mask

        ds = _orb_joined(workers)
        m = inplay_mask(ds, news or "none")
        ds = ds[~m] if complement else ds[m]
        if start is not None:
            ds = ds[pd.to_datetime(ds["timestamp"]).dt.date >= start]
        return ds.reset_index(drop=True)

    return build


def _top3_builder(e, workers: int = 2, progress=None):
    from .r9 import first_k_per_day

    ds = _orb_joined(workers)
    return first_k_per_day(ds[ds["rank"] <= 3], 3)


register(Experiment(ORB_ALL, "R9 H1 reference: ORB + R1 cost floor (0.05R), all 106 names, dev",
                    start=DEV[0], end=DEV[1], builder=_orb_all_builder, tags=["r9", "minute"]))
register(Experiment("r9-h1-8k", "R9 H1a: ORB + floor on in-play names (|gap|>=2%, 8-K in 18h, relvol5>=2), dev",
                    start=DEV[0], end=DEV[1], builder=_subset_builder("8k"), tags=["r9", "minute"]))
register(Experiment("r9-h1-gaprv", "R9 H1b: ORB + floor on |gap|>=2% and relvol5>=2 (no news requirement), dev",
                    start=DEV[0], end=DEV[1], builder=_subset_builder(None), tags=["r9", "minute"]))
register(Experiment("r9-h1-alpaca", "R9 H1c (diagnostic): ORB + floor, |gap|>=2%, Alpaca headline in 18h, relvol5>=2, 2026-04-29..09-30",
                    start=ALPACA_START, end=DEV[1], builder=_subset_builder("alpaca", start=ALPACA_START), tags=["r9", "minute"]))
register(Experiment("r9-h1-not", "R9 H1 comparison: ORB + floor on names NOT in play by the H1b rule, dev",
                    start=DEV[0], end=DEV[1], builder=_subset_builder(None, complement=True), tags=["r9", "minute"]))
register(Experiment(H3_NAME, "R9 H3: ORB + floor on the top 3 scanner names a day, first 3 trades a day, dev",
                    start=DEV[0], end=DEV[1], builder=_top3_builder, tags=["r9", "minute"]))

MINUTE_EXPERIMENTS = [
    (ORB_ALL, "orb-all (106 names)"),
    ("r9-h1-8k", "H1a in play, 8-K news"),
    ("r9-h1-gaprv", "H1b in play, gap + relvol"),
    ("r9-h1-alpaca", "H1c in play, Alpaca news (2026-04-29..)"),
    ("r9-h1-not", "not in play (H1b complement)"),
    (H3_NAME, "H3 top 3 a day, first 3 trades"),
]


# ---------------------------------------------------------------------------------------------
# H2 execution check (pre-registered above; implemented after the run showed the H2 pick passed
# check: net R +0.144 with the day CI [+0.0003, +0.298] on 237 trades). Same cell, dev only, entry at
# the 09:31 bar open instead of the official open (the gap is fully known by then).
# ---------------------------------------------------------------------------------------------
H2X_CELL = "h2-cont-news-g4-8"
H2X_NAME = "r9-h2x-cont-news-g4-8-0931-dev"


def passed_check(key: str) -> bool:
    """The check-period rule for a discovery pick: net R > 0 with the day-bootstrap CI above 0."""
    from .experiments import REGISTRY, load_or_build
    from .r9 import describe

    d = describe(load_or_build(REGISTRY[exp_name(key, "check")]), N_CONFIGS)
    return d.get("trades", 0) > 0 and d["net_r"]["avg"] > 0 and d["net_r"]["lo"] > 0


def _h2x_builder(e, workers: int = 1, progress=None):
    from datetime import time

    from .r9 import gap_dataset

    m, n, b = H2_CELLS[H2X_CELL]
    return gap_dataset(m, n, b, e.start, e.end, entry_minute=time(9, 31))


register(Experiment(H2X_NAME, "R9 H2 execution check: h2-cont-news-g4-8 on dev, entry at the 09:31 bar open",
                    start=DEV[0], end=DEV[1], builder=_h2x_builder, tags=["r9", "daily", "h2", "minute"]))
