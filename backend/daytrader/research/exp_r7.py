"""R7 (#55): can ML *find* setups? Candidate grid + net-R model + cross-sectional ranking.

PRE-REGISTRATION (written and committed before any R7 model was trained or any grid result seen).

Data: the research universe (109 symbols), DEV period only, 2024-01-02..2026-09-30. The holdout
(2026-10-01 onward) is never built or read. `ScheduledEntry` emits a long and a short candidate for
every symbol at 10:00, 10:30, ..., 14:30 ET (30-minute slots, 10 per day: the 15-minute grid would
double the rows and memory on a shared machine while adjacent slots overlap heavily in a 60-minute
hold). Bracket: stop = 1.0 x ATR(14) of 15-minute bars, floored so expected cost <= 0.05R; target 2R;
max hold 60 bars; flat by 3:55pm. Entry at the next bar's open via simulate_fill (ml/grid.py
reproduces it exactly, see tests/test_r7.py). Features: ml/grid.R7_FEATURES (47 features: the
existing setup/context/regime/market features, multi-horizon returns 5/15/30/60 min, volume trend,
15-min ATR and 12 cross-sectional percentile ranks; directional ones side-aligned).

Model (one, shared by all variants): ml/netr.run with target "net_reg" (Huber regression on net R),
NET_PARAMS unchanged (LightGBM n_jobs=1), seeds (0, 1, 2); last 20% of dev days = the model's TEST
period; 4 walk-forward folds before it with a 1-day embargo; the threshold is picked on the walk-
forward OOS predictions only, over keep fractions R7_KEEP_FRACS with at least 300 OOS trades.

H0 (sanity): the mean net R of ALL grid candidates is about minus the cost (gross ~0, net ~-0.05R),
     i.e. the grid is a random baseline.
H1 (a, absolute): TEST candidates with score >= the OOS threshold earn net >= +0.10R with the day-
     clustered 95% CI excluding 0, >= 300 trades, positive in >= 2/3 of months and both half-years,
     and beat the same-slot random baseline (mean net R of all candidates at the same minute and side).
H2 (b, cross-sectional): at each slot, long the N=3 symbols with the highest directional score
     (pred_long - pred_short)/2 and short the N=3 lowest, regardless of level; same criteria.
H3 (c, top-k): (a) under the top-k-per-day rule: candidates above the threshold, in time order (same
     minute: best score first), the first k=3 per day, one per symbol; same criteria.
Prior: no edge. Intraday predictability is small and the cost (~0.05R per trade by construction) is
large. If anything shows up it is most likely in (b). Also reported (not criteria): test rank IC of
the directional score vs the long candidate's gross R at each slot, score deciles, feature-importance
stability across folds.

At most 3 rounds. Round 2/3 hypotheses, if any, are appended below BEFORE they are run.
"""

from __future__ import annotations

from datetime import date

from ..strategies.scheduled import ScheduledEntry, ScheduledParams
from .experiments import Experiment, register

R7_START = date(2024, 1, 2)
R7_END = date(2026, 9, 30)  # last dev day; the holdout is never built
R7_PARAMS = ScheduledParams()  # 30-min slots, 1.0 x ATR15, 2R, 60 bars, cost <= 0.05R
R7_SEEDS = (0, 1, 2)
R7_KEEP_FRACS = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0]
R7_MIN_N = 300
R7_N_XS = 3
R7_TOPK = 3

R7 = dict(strategies=lambda: [ScheduledEntry(R7_PARAMS)], start=R7_START, end=R7_END, baseline_draws=0, tags=["r7"])

# Round 1 (pre-registered together). The dataset is built by research/r7.py (fast grid labels);
# these entries name the logged rows in docs/experiments.csv.
register(Experiment("r7-grid-all", "H0 sanity: every grid candidate (long+short, 30-min slots, 1xATR15 stop, 2R, 60 bars); "
                    "expect gross ~0, net ~ -cost", **R7))
register(Experiment("r7-a-abs", "H1 (a): net_reg on R7_FEATURES, score >= OOS threshold, model TEST period; "
                    "baseline = all candidates at the same minute and side", **R7))
register(Experiment("r7-b-xs", "H2 (b): each slot long top-3 / short bottom-3 symbols by (pred_long - pred_short)/2, "
                    "model TEST period", **R7))
register(Experiment("r7-c-topk3", "H3 (c): (a) + first 3 per day in time order (same minute best first), "
                    "one per symbol, model TEST period", **R7))
