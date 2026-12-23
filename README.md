# dayTrader

[![CI](https://github.com/PrathamMehta1178/dayTrader/actions/workflows/ci.yml/badge.svg)](https://github.com/PrathamMehta1178/dayTrader/actions/workflows/ci.yml)

A human-in-the-loop day trading assistant. The bot scans US stocks during market hours and proposes
trades. For each one it shows the full decision trail: which rules fired and with what values, what the
ML model thinks and why, how the position was sized, and a plain-English rationale. A human trader
reviews each proposal and approves or rejects it. Only approved trades are sent to the broker.

> **Fake money only, by design.** dayTrader trades exclusively in an Alpaca *paper* account: a
> simulated balance that fills against real market prices. There is no setting to enable real-money
> trading, live API keys are refused at startup, and a test fails if any code tries to create a
> non-paper client. Nothing here is financial advice.
>
> **Status:** the engine, replay mode, API and dashboard work end to end (paper orders are next).
> **No strategy has shown a net edge after costs yet**, so the engine runs every strategy in
> *shadow mode*: signals are logged for research and never shown as trades. See
> [docs/RESEARCH.md](docs/RESEARCH.md).

## How it works

```
Alpaca market data ──► rule strategies ──► edge gate ──► ML scorer ──► risk engine ──► daily budget
                          (checks)        (shadow if    (expected     (sizing)        (k per day)
                                           no edge)      net R + SHAP)                      │
       Alpaca order ◄── re-validate ◄── trader approves ◄── dashboard + email ◄── LLM explainer
```

1. **Rule strategies** (Opening Range Breakout, VWAP mean reversion) watch 1-minute bars and emit a
   *setup* when every check passes. Each check records its actual value and threshold.
2. **Edge gate**: a strategy may only propose once it meets the research success criteria; until then
   its setups are stored as SHADOW rows. No strategy is enabled today.
3. **ML scorer** (LightGBM) estimates the setup's expected result in R *after trading costs*.
   SHAP values show which features pushed the score up or down. Setups below the threshold are dropped.
4. **Risk engine** sizes the position from account risk %, and blocks trades that would breach the
   daily loss limit, max open positions (pending proposals count), buying power, or the close.
5. **Daily budget**: at most k proposals per session (default 3).
6. **Local LLM** (Ollama) turns the structured trail into a short readable rationale. It explains;
   it never decides.
7. **Dashboard + email**: the trader sees the proposal live, drills into the trail, and approves or rejects.
8. **Execution**: on approval the price is re-checked, then a bracket order (entry, stop, target) goes to Alpaca.

## Features

| Area | Feature | Status |
|---|---|---|
| Data | Historical 1-min and daily bars from Alpaca (split-adjusted) with local parquet cache | ✅ |
| Data | Live IEX bar stream (~30 symbol watchlist) | ✅ |
| Data | Market calendar: holidays and half days | ✅ |
| Signals | Causal indicators: VWAP, ATR, RSI, opening range, relative volume, regime features | ✅ |
| Signals | Opening Range Breakout and VWAP mean reversion, each with a decision trail | ✅ |
| ML | Net-of-cost labels (next-bar fill + slippage model) and walk-forward LightGBM | ✅ |
| ML | Per-setup SHAP explanations and a versioned model registry | ✅ |
| Backtest | Portfolio backtest with the same strategy/ML/risk code, incl. top-k per day | ✅ |
| Research | Harness: experiment registry, day-bootstrap CIs, random baselines, locked holdout | ✅ |
| Risk | Position sizing, daily loss limit, max positions, buying power, time to close | ✅ |
| Risk | Shortability / easy to borrow, short-sale restriction (Rule 201), halts, earnings days | ✅ |
| Workflow | Proposal lifecycle (shadow / proposed → approved → filled → closed) in SQLite | ✅ |
| Engine | Live engine with edge / model / risk / budget gates; shadow mode | ✅ |
| Engine | Replay any past session through the live engine (`daytrader replay`) | ✅ |
| API | FastAPI REST + websocket (`daytrader serve`) | ✅ |
| UI | React dashboard: live feed, proposal detail with chart, approve/reject, positions & P&L | ✅ |
| Explain | Ollama-written rationale per proposal, number-checked against the trail, template fallback | ✅ |
| Alerts | Gmail emails: new proposals, fills/closes/cancels/expiries, end-of-day summary (outbox until Gmail is set up) | ✅ |
| Execution | Approval price re-check, Alpaca paper bracket orders, order sync | ✅ |
| Execution | End-of-day flatten | 🔜 |
| Journal | Stats by day/strategy/side, notes and tags, wash-sale flag, CSV export | ✅ |
| Journal | "What would have happened" for shadow/rejected/expired proposals (forward test, net of costs) | ✅ |
| Auth | Single-user login (`DASHBOARD_PASSWORD`), session cookie, CSRF/origin checks | ✅ |

## Roadmap

Each phase is a [milestone](../../milestones); progress is tracked on the [project board](https://github.com/users/PrathamMehta1178/projects/1).

- **Phase 0: Foundation.** ✅ Repo, tooling, config, CI, [setup guide](docs/SETUP.md).
- **Phase 1: Data & signals.** ✅ Historical data, indicators, two rule strategies, `daytrader scan` CLI.
- **Phase 2: Backtest & ML.** ✅ Backtester, labels, features, walk-forward training, SHAP.
- **Research: find an edge.** ✅ Done, no edge found. Harness, baseline, ML grading (R4), trend/gap
  strategies (R3), entry filters (R2), stops/exits/timeframe (R1), longer horizon (R6), RSI(2) robustness
  (R6b: market drift, not an edge), ML setup discovery (R7), top-k per day. Every strategy stays in shadow
  mode until one passes the success criteria. See [docs/RESEARCH.md](docs/RESEARCH.md).
- **Phase 3: Proposal engine.** ✅ Risk engine, proposal store, live engine (shadow mode), replay, Ollama explainer.
- **Phase 4: Dashboard & execution.** ✅ FastAPI + websocket API, React dashboard, approval price re-check, Alpaca paper bracket orders, positions & P&L, login (#23).
- **Phase 5: Alerts.** ✅ Gmail email notifications (needs a Gmail app password, see [docs/SETUP.md](docs/SETUP.md#4-gmail-alerts)).
- **Phase 6: Operations.** ✅ Performance stats, shadow forward test and journal (#34). 🔜 Position monitoring, end-of-day flatten.

## Everything is free

| Need | Tool |
|---|---|
| Broker + market data | [Alpaca](https://alpaca.markets) paper account (free IEX real-time, free historical SIP) |
| ML | LightGBM, scikit-learn, SHAP |
| LLM | [Ollama](https://ollama.com) running locally (e.g. `qwen2.5:7b`) |
| Alerts | Gmail SMTP with an app password |
| Storage | SQLite |

## Getting started

Full walkthrough: [docs/SETUP.md](docs/SETUP.md). Requires [uv](https://docs.astral.sh/uv/) and Node 20+.

```bash
cp .env.example .env          # add your Alpaca paper keys (see docs/SETUP.md)
cd backend
uv sync
uv run pytest
uv run daytrader scan --date 2026-12-18 --symbols AAPL,NVDA
uv run daytrader replay --date 2026-05-15 --symbols MSFT   # run the live engine on a past day
uv run daytrader serve                                     # API + explanations + email alerts on http://127.0.0.1:8000
uv run daytrader notify test                               # test email (written to backend/outbox/ until Gmail is set up)
uv run daytrader research list                             # research experiments
```

## Run the dashboard

Two terminals:

```bash
# 1. API (REST + websocket) on http://127.0.0.1:8000
cd backend
uv run daytrader serve

# 2. Dashboard on http://localhost:5173 (proxies /api and /ws to the API)
cd frontend
npm install        # first time only
npm run dev
```

The dashboard has a live proposal feed, a detail page for each proposal (chart, every check, ML score,
sizing, rationale, audit trail), approve/reject with a confirm step, and a positions & orders page for
the paper account (P&L, working orders, close a position with a confirm step), and a **Journal & stats**
page: win rate, average R and $, P&L, drawdown, hold time and approval rate by day, strategy and side;
what shadow, rejected and expired proposals would have done (simulated net of costs once the session is
over, so shadow mode works as a forward test); per-trade notes and tags, wash-sale flags (informational:
paper trades have no tax effect) and CSV export. Every page shows the "Paper trading — fake money only"
banner.

**Login.** Set `DASHBOARD_PASSWORD` in `.env` to require a login (HttpOnly session cookie, 12 h). Without
it there is no auth: the header says "No auth (localhost only)", the API only answers this computer, and
`daytrader serve --host 0.0.0.0` refuses to start. See [docs/SETUP.md](docs/SETUP.md#6-dashboard-login).

**What approving does.** The API fetches the latest trade and re-checks the proposal: if price went
through the stop, reached the target, or moved more than `APPROVE_MAX_DRIFT_R` (0.25 R) from the entry,
the proposal expires; if a risk limit fails now (positions, daily loss, buying power, shortability, SSR,
halt), it stays pending and the reason is shown. Both are recorded in the audit trail. If the check
passes, a bracket order (limit entry at the proposed price, stop-loss and take-profit legs, `day`) goes to
the Alpaca **paper** account, and the order sync (every 5 s) moves the proposal to filled and closed with
its realized P&L. An entry still unfilled after 15 minutes is cancelled. Approving therefore needs paper
keys and an open market. `EXECUTION_ENABLED=false` keeps the re-check but sends no orders. Earnings days
come from a hand-maintained `backend/earnings_dates.csv` (`symbol,date` rows); symbols not in it show as
"unknown" in the trail.

**End of day and reconciliation.** Every strategy is intraday and the bracket legs are `day` orders, so
`serve` flattens before the close: from 15:50 ET approvals are refused, and at 15:55 ET (5 and 10 minutes
before the close on Alpaca's market clock, so half days move with it) it cancels dayTrader's open entries
and bracket legs and closes its positions at market, recorded as `eod_flatten` with P&L. A server started
later flattens right away if the market is still open; anything still open a minute before the close is
emailed as an alert. Once at startup and every minute it also reconciles the database with the paper
account: missed fills and closes are fixed through the normal transitions, anything ambiguous is a warning
in the proposal's audit trail and on the positions page (`GET /api/health/broker`). Orders and positions
dayTrader did not create are reported and never touched.

**Trying it outside market hours.** Insert a few demo proposals into your local database:

```bash
cd backend
uv run python scripts/seed_demo.py            # 3 demo proposals + 1 shadow signal
uv run python scripts/seed_demo.py --drip 8   # one every 8 s, to watch the live feed update
uv run python scripts/seed_demo.py --clear    # remove earlier demo proposals first
```

The script runs the real strategies on cached bars for 2026-05-15, so the charts and checks are real. The
ML numbers are made up, and every demo proposal says "DEMO DATA" in its rationale and the UI. Charts need
cached bars or Alpaca keys. If your bar cache is in another checkout, set `CACHE_DIR` for both `serve` and the
seed script.

To watch the real engine instead, replay a past session into the replay database and point the API at it:

```bash
cd backend
DATABASE_URL=sqlite:///replay.db uv run daytrader serve          # terminal 1
uv run daytrader replay --date 2026-05-15 --symbols MSFT --speed 60   # terminal 2
```

While no strategy has a net edge, the engine runs in shadow mode, so replayed signals are `SHADOW`. Tick
"Show shadow signals" in the feed to see them. They can be inspected but never approved.

Frontend tests: `cd frontend && npm test` (Vitest). Production build: `npm run build`.

## Layout

```
backend/daytrader/
  config.py          settings from .env
  data/              Alpaca historical + live data
  indicators.py      causal intraday indicators
  strategies/        rule strategies and the decision-trail model
  ml/                labels, features, training, scoring, SHAP
  risk.py            position sizing and account limits
  proposals/         proposal store and state machine (SQLite)
  engine/            live engine and replay
  api/               FastAPI REST + websocket, login (auth.py)
  journal/           stats, hypothetical outcomes of never-traded proposals, wash-sale flags, CSV
  explain/           Ollama explanations, grounded in the trail (template fallback)
  notify/            email alerts: Gmail SMTP or backend/outbox/, end-of-day summary
  followup.py        follows the audit log: queues explanations, sends alerts
  backtest.py        portfolio backtest
  research/          experiment harness and research tracks (R0-R7)
  broker.py          the only place a (paper-only) trading client is created
  cli.py             `daytrader` command
backend/scripts/     dev helpers (seed_demo.py: demo proposals for the dashboard)
frontend/            React dashboard: Vite + TypeScript, lightweight-charts
docs/ARCHITECTURE.md design notes
docs/SETUP.md       setup guide: Alpaca, Ollama, Gmail app password
```
