# Architecture

How dayTrader turns market data into a trade a human can approve, and how it keeps that trade on paper.
New here? Read the [README](../README.md) first and follow the [demo](DEMO.md). This page goes one level deeper:
every box below is a real module, with its file path.

- [The big picture](#the-big-picture)
- [A trading day](#a-trading-day)
- [Components](#components)
- [The proposal lifecycle](#the-proposal-lifecycle)
- [Paper-only safety](#paper-only-safety-defence-in-depth)
- [Research vs live data](#research-vs-live-data)
- [Design decisions](#design-decisions-and-why)
- [Module map](#module-map)
- [Testing and CI](#testing-and-ci)

## The big picture

```mermaid
flowchart LR
    subgraph Data
        IEX[Alpaca IEX stream<br/>live 1-min bars]
        SIP[Alpaca SIP history<br/>parquet cache]
    end
    subgraph Engine["Proposal engine (engine/)"]
        STRAT[Rule strategies<br/>ORB, VWAP reversion<br/>each emits checks]
        GATES{Gates<br/>1 strategy enabled?<br/>2 ML score<br/>3 risk<br/>4 daily budget k}
    end
    DB[(SQLite<br/>proposals, orders,<br/>audit events)]
    LLM[Ollama qwen2.5:7b<br/>writes the rationale]
    MAIL[Gmail SMTP<br/>or outbox/ files]
    UI[React dashboard<br/>feed, detail, approve]
    REVAL[Re-validate<br/>price + risk]
    ALP[Alpaca PAPER<br/>bracket order]

    IEX --> STRAT
    SIP -. replay .-> STRAT
    STRAT --> GATES
    GATES -- all pass --> DB
    GATES -- any fails --> SHADOW[SHADOW row<br/>logged, never shown]
    SHADOW --> DB
    DB --> LLM --> DB
    DB --> MAIL
    DB <--> UI
    UI -- trader approves --> REVAL --> ALP
    ALP -- fills, exits --> DB
```

A **proposal** is the unit of work: one stock, one direction, an entry, a stop, a target and a size, plus the full
decision trail that produced them. The engine creates it, the trader decides on it, and the execution layer carries it
to the broker. Every change is written to an audit log.

## A trading day

All times are US Eastern. On a half day (close at 13:00) everything that is tied to the close moves 3 hours earlier.

| Time | What happens | Where |
|---|---|---|
| startup | reconcile the database with the broker (positions held overnight, orphan orders) | `execution/reconcile.py` |
| 09:30 | market opens; 1-minute bars stream in for the watchlist (`WATCHLIST`, 9 liquid names by default) | `data/live.py`, `engine/live.py` |
| 09:30-15:45 | each new bar runs every strategy; a setup that passes all four gates becomes a proposal | `engine/core.py` |
| on proposal | dashboard updates over a websocket; Ollama writes a rationale; an email goes out | `api/events.py`, `explain/`, `notify/` |
| any time | trader approves (optionally fewer shares) or rejects; approval re-checks price and risk first | `execution/revalidate.py` |
| every 5 s | order status synced from Alpaca: fills, stop or target exits | `execution/alpaca.py` |
| every 30 s | halt watcher: no trade for 5 minutes in a held name means a suspected halt | `execution/server.py` |
| every 60 s | reconcile again | `execution/reconcile.py` |
| 15:50 | approval cutoff: approvals are refused from here on | `config.py` (`eod_approval_cutoff_minutes_before_close`) |
| 15:55 | end-of-day flatten: cancel working orders, close every position | `execution/eod.py` |
| 16:10 | end-of-day summary email | `notify/summary.py`, `followup.py` |

No new entry is allowed in the last 15 minutes (`risk.py`, `no_entry_minutes_before_close`). An unfilled entry is
cancelled after 15 minutes. A proposal nobody acts on expires after 5 minutes, or sooner if the price drifts away
from the plan.

## Components

### Data (`data/`)
- **`historical.py`**: split-adjusted SIP minute bars from Alpaca, cached as parquet: one file per symbol-day for
  2024 onward, and a 2016-2023 archive with one file per symbol-year. The archive refuses later dates.
- **`live.py`**: the IEX websocket (free plan, real time, about 30 symbols at once) turned into 1-minute bars.
- **`quotes.py`**: historical bid and ask prices for research round R15, in a resumable SQLite file. It refuses any time in the holdout.
- **`daily.py`, `calendar.py`, `resample.py`**: daily bars, the market calendar (early closes, holidays) and
  5/15-minute resampling.
- **`edgar.py`, `news.py`**: SEC 8-K filing times and Alpaca headlines, used by research only. EDGAR requests send a
  generic User-Agent.
- **`news_live.py`**: `daytrader news-collect` checks Alpaca for headlines once a minute and records when *we* first saw
  each version, plus when it was listening, so an outage never looks like a quiet day. Headlines only, saved in
  `backend/news_live.db`, started by hand, never touches proposals or orders. The headlines fall in the locked research
  period, so `known_at` refuses to return them until the user approves a test design. They are for personal,
  non-commercial use under Alpaca's data terms: don't commit or share the file.

### Strategies and the decision trail (`strategies/`)
A strategy looks at a symbol's bars and returns a `Setup` (`strategies/base.py`) when every rule passes. Each rule is
a `Check(name, passed, value, threshold, detail)`, so the trail records the *actual numbers*, not just "it fired".
The two live strategies:
- **Opening Range Breakout** (`orb.py`): price breaks the high or low of the first 15 minutes, on above-normal volume.
- **VWAP mean reversion** (`vwap_reversion.py`): price stretched several ATRs from VWAP, betting on a snap-back.

Research added more (trend pullback, gap, RSI(2) daily swing, ORB fade) and wrappers that compose with any strategy:
`FilteredStrategy` (extra filter checks), `OnTimeframe` (5/15-minute signals) and `WiderStops` (stop floors).

### ML scorer (`ml/`)
A LightGBM model scores each setup. There are two kinds, and every score is shown with a label saying which it is:
- **Before costs** (`ml/train.py`, target `gross_cls`, the `daytrader train` default): the chance of reaching the target
  before the stop, turned into expected R. The only model saved so far, `20261221-150852`, is this kind.
- **After costs** (`ml/netr.py`, the `net_*` targets): trained on net R from the backtester's fill simulator
  (`backtest.simulate_fill`, `costs.py`), with a 1-day embargo between training and validation. Five models that differ only in random seed are averaged,
  both when testing and when scoring.

Both train walk-forward by day, drop the locked holdout first, and report on the test period how well predicted
probabilities matched what happened (`ml/calibration.py`). SHAP values (`ml/model.py`) list the features that pushed the
score up or down. They describe the model, not what causes prices to move. Each saved model records its code revision,
data hash, settings and library versions, and each stored score keeps all its inputs, so it can be recomputed.

### Risk engine (`risk.py`)
- **Sizing:** shares = (0.5% of equity) / (entry - stop), capped at 25% of equity per position and by buying power.
- **Blocks:** daily loss beyond 2%, 3 open positions (pending proposals count), entries in the last 15 minutes, and
  symbol checks: halted or not tradable, shorts that aren't easy to borrow, shorts under the short-sale restriction
  (Rule 201).
- **Earnings day:** flagged from `backend/earnings_dates.csv`.

### Engine and gates (`engine/`)
`Engine.decide()` (`engine/core.py`) runs four gates in order and records every one in the trail:

1. **strategy enabled**: only strategies listed in `ENGINE_ENABLED_STRATEGIES` may propose. A strategy should be
   enabled only after it passes the research bar, and **none has**, so in normal use every setup is SHADOW.
2. **model**: ML score at or above the threshold.
3. **risk**: `risk.evaluate` passes.
4. **daily budget**: at most k = 3 proposals a session.

Pass all four and it's a PROPOSED row. Fail any and it's a SHADOW row: stored with its reason, never shown or
approvable, and later scored as a forward test. The same engine runs live (`engine/live.py`, IEX) and in replay
(`engine/replay.py`: SIP bars, a fake clock and a stub $100k account, never the broker).

### Explanations (`explain/`)
`explain/facts.py` turns the trail into a fact sheet, and Ollama (`qwen2.5:7b`, local and free) writes 3-5 plain
sentences from it. `explain/validate.py` rejects text with a number that isn't in the facts, the wrong direction or plan
levels, or common wording for predictions and advice. It is a rule filter, not a judge of meaning. If it rejects, or
when Ollama is down, a template (`explain/template.py`) is used instead. **The LLM explains; it never decides.**

### Notifications (`notify/`, `followup.py`)
Gmail SMTP with an app password (STARTTLS on port 587). With no credentials, each email is written to
`backend/outbox/` instead, so nothing is lost. Emails go out for new proposals, fills and closes, alerts (broker
mismatches, flatten problems) and the 16:10 summary. `followup.py` watches the audit log and triggers the
explanation and the emails.

### Execution (`execution/`)
- **`revalidate.py`**: on approve, fetch the latest trade and re-check freshness, the cutoff, stop or target already
  hit, drift (more than 0.25R from entry means stale) and risk again. A stale plan becomes EXPIRED; any other failure
  leaves it PROPOSED.
- **`alpaca.py`**: a bracket limit order (entry, take-profit and stop-loss) with a deterministic `client_order_id`
  (`dt-<id>-<ts>`), so a retry can never double-submit. A poller syncs fills and exits.
- **`eod.py`**: approval cutoff and flatten, timed from Alpaca's own clock, so half days work.
- **`reconcile.py`**: compares the database with the broker and raises warnings (e.g. `held_overnight`, unknown
  positions), shown at `GET /api/health/broker`.
- **`server.py`**: wires all of the above into the API process as background tasks.

### API (`api/`)
FastAPI, with REST and a websocket. Proposals (`list`, `get`, `approve`, `reject`, `bars`), broker (account,
positions, orders, P&L, close a position), journal (entries, stats, CSV export) and ops (status, broker health).
`api/auth.py` adds an optional `DASHBOARD_PASSWORD` cookie session that covers `/api/*` and `/ws`, with origin checks.
Without a password the server binds to localhost only.

### Dashboard (`frontend/`)
Vite + React + TypeScript, with lightweight-charts. Pages: **Feed** (live proposals), **Proposal** (chart with
entry/stop/target, every check, ML score and SHAP, sizing, rationale, audit trail, approve/reject with a share
override), **Broker** (positions, orders, P&L), **Journal** (stats by day, strategy and side; what shadow and rejected
ideas would have done; notes, tags, wash-sale flags, CSV) and **Login**. Every page shows a "Paper trading — fake money
only" banner.

### Journal (`journal/`)
Realized trades plus **hypothetical outcomes**: what each SHADOW, REJECTED or EXPIRED proposal would have done,
simulated after the session with the same fill model and cached in `hypothetical_outcomes`. This makes shadow mode a
live forward test. Wash-sale flags are informational (paper trades have no tax effect).

## The proposal lifecycle

```mermaid
stateDiagram-v2
    [*] --> PROPOSED: all gates pass
    [*] --> SHADOW: any gate fails (terminal)
    PROPOSED --> APPROVED: trader approves + re-validation ok
    PROPOSED --> REJECTED: trader rejects
    PROPOSED --> EXPIRED: TTL, price drift, or stale on approve
    APPROVED --> SUBMITTED: bracket order accepted
    APPROVED --> CANCELLED
    SUBMITTED --> FILLED: entry fills
    SUBMITTED --> CANCELLED: 15-min entry timeout / flatten
    FILLED --> CLOSED: target, stop, or 15:55 flatten
```

Every transition is a conditional `UPDATE ... WHERE status = <expected>` plus an audit event in the same transaction
(`proposals/service.py`). Two approvals of the same proposal can never both succeed.

## Paper-only safety (defence in depth)

dayTrader has **no real-money mode**. Several independent layers each make one impossible:

1. **One door to the broker.** `broker.py::get_trading_client()` is the only place a trading client is created, and it
   always passes `paper=True`.
2. **Live keys refused.** `check_paper_keys` rejects live-account keys (prefix `AK`) at startup, and settings have no live switch.
3. **Checked before every write.** `broker.assert_paper_client(client)` confirms the client points at
   `paper-api.alpaca.markets` before every submit, cancel and close.
4. **Tests enforce it.** `tests/test_paper_only.py` fails if any module other than `broker.py` constructs a `TradingClient`, if live keys are accepted, or if a live setting appears.
5. **Human approval.** Nothing is sent without a click, and the click re-validates first.
6. **Shadow by default.** No strategy is enabled, so the normal engine proposes nothing at all.

## Research vs live data

| | Research and backtests | Live engine |
|---|---|---|
| Feed | Alpaca **SIP** (all US venues), free when more than 15 minutes old | Alpaca **IEX** websocket, real time (a few % of volume) |
| Universe | point-in-time S&P 500 (2016-2026), or 109 liquid names | `WATCHLIST` (9 names by default; the free IEX stream allows about 30) |
| Clock | simulated | real |
| Fills | `backtest.simulate_fill`: next-bar open, slippage = max(2 bps, 10% of 1-min ATR) per side | Alpaca paper fills |

What the simulation leaves out: partial fills, rejected orders, halts during a trade, delays beyond the next bar, borrow
fees on intraday shorts, and market impact beyond the slippage formula. It also enters at the next bar's open, while live
orders default to a limit at the planned entry (`EXECUTION_ENTRY_TYPE`), so some simulated trades would not fill live.

If a strategy ever passes research, its signals must be re-checked on IEX bars before it goes live: IEX prints are
thinner, so ranges and volume differ.

## Design decisions and why

| Decision | Why |
|---|---|
| Human approves every trade | The goal is an assistant, not an autopilot. The trail exists so the human can judge. |
| Rules find setups, ML only grades them | Rules are inspectable and produce checks a person can read; the model can't invent trades. |
| Score = expected R after costs | An early model ranked "wins" well (AUC 0.67) but lost money; costs dominate small intraday moves. |
| LLM explains, never decides; numbers validated | Local, free, and it can't hallucinate a price into the rationale. |
| Shadow mode instead of deleting strategies | Keeps the full pipeline running and turns every day into a forward test. |
| Locked holdout from 2026-10-01 | No research round has used it, so a new idea can still get one honest final look. ORB, VWAP reversion and the first ML model were already tested on part of it, before it was locked. |
| SQLite + conditional updates | Free, zero setup, and the state machine stays correct under concurrent clicks. |
| Everything free | Alpaca free plan, Ollama, Gmail SMTP, local SQLite. No paid service anywhere. |

## Module map

```
backend/daytrader/
  config.py           settings from .env (pydantic-settings)
  broker.py           the ONLY trading-client factory (paper=True, live keys refused)
  data/               historical.py (SIP cache + archive), live.py (IEX stream), daily.py, calendar.py,
                      resample.py, edgar.py, news.py, news_live.py
  indicators.py       VWAP, ATR, RSI, relative volume, opening range
  strategies/         base.py (Check, Setup, Strategy), orb.py, vwap_reversion.py, research strategies,
                      filters.py / timeframe.py / stops.py wrappers
  costs.py            cost model shared by labels, backtests and research
  backtest.py, exits.py   fill simulation and exit policies
  ml/                 features.py, labeling.py, dataset.py, netr.py (net-R model), model.py (score + SHAP)
  risk.py             sizing and blocks
  engine/             core.py (gates), live.py, replay.py, config.py
  proposals/          models.py (SQLAlchemy), service.py (state machine), db.py
  explain/            facts.py, ollama.py, validate.py, template.py, worker.py
  notify/             mailer.py (SMTP / outbox), emails.py, summary.py, store.py
  execution/          revalidate.py, alpaca.py, eod.py, reconcile.py, server.py
  journal/            outcomes.py (hypothetical), stats.py, wash.py
  api/                app.py, auth.py, routes_*.py, events.py (websocket)
  research/           harness (experiments.py, report.py) and one runner per round (r6b.py ... r15.py)
  cli.py              `daytrader ...` commands
frontend/src/         pages/ (Feed, Proposal, Broker, Journal, Login), components/, api/
docs/                 README companions: DEMO, RESEARCH_SUMMARY, RESEARCH (lab notebook), SETUP
```

## Testing and CI

- More than 530 backend tests (pytest) and about 50 frontend tests (vitest). Alpaca is always mocked, and
  strategies, labels and fills are tested on synthetic bars, so results are deterministic.
- Research code has its own guards in tests: no future data, point-in-time membership, and the holdout is never read.
- GitHub Actions runs both suites on every pull request (`.github/workflows/ci.yml`).
