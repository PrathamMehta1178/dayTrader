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
> **Status:** early development.

## How it works

```
Alpaca market data ──► rule strategies ──► ML scorer ──► risk engine ──► local LLM explainer
                          (checks)        (prob + SHAP)    (sizing)         (rationale)
                                                                                 │
                       Alpaca order ◄── re-validate ◄── trader approves ◄── dashboard + email
```

1. **Rule strategies** (Opening Range Breakout, VWAP mean reversion) watch 1-minute bars and emit a
   *setup* when every check passes. Each check records its actual value and threshold.
2. **ML meta-model** (LightGBM) estimates the probability that a setup hits its target before its stop.
   SHAP values show which features pushed the score up or down. Low-scoring setups are filtered out.
3. **Risk engine** sizes the position from account risk %, and blocks trades that would breach the
   daily loss limit, the max open positions, or the pattern-day-trader rule.
4. **Local LLM** (Ollama) turns the structured trail into a short readable rationale. It explains;
   it never decides.
5. **Dashboard + email**: the trader sees the proposal live, drills into the trail, and approves or rejects.
6. **Execution**: on approval the price is re-checked, then a bracket order (entry, stop, target) goes to Alpaca.

## Features

| Area | Feature | Status |
|---|---|---|
| Data | Historical 1-min bars from Alpaca with local parquet cache | ✅ written |
| Data | Live IEX bar stream (~30 symbol watchlist) | 🔜 |
| Signals | Causal indicators: VWAP, ATR, RSI, opening range, relative volume | ✅ written |
| Signals | Opening Range Breakout strategy with decision trail | ✅ written |
| Signals | VWAP mean reversion strategy with decision trail | ✅ written |
| ML | Triple-barrier labeling of historical setups | 🔜 |
| ML | Walk-forward LightGBM training + SHAP explanations | 🔜 |
| Backtest | Replay history through the same strategy/ML/risk code | 🔜 |
| Risk | Position sizing, daily loss limit, max positions, PDT check | 🔜 |
| Explain | Ollama-written rationale per proposal | 🔜 |
| Workflow | Proposal lifecycle (proposed → approved → filled → closed) in SQLite | 🔜 |
| UI | React dashboard: live feed, proposal detail, approve/reject | 🔜 |
| UI | Chart with entry/stop/target, checks table, SHAP bars | 🔜 |
| Alerts | Gmail email alerts with link to the dashboard | 🔜 |
| Execution | Alpaca paper bracket orders, position sync, end-of-day flatten | 🔜 |

## Roadmap

Each phase is a [milestone](../../milestones); progress is tracked on the [project board](https://github.com/users/PrathamMehta1178/projects/1).

- **Phase 0: Foundation.** Repo, tooling, config, CI, setup docs.
- **Phase 1: Data & signals.** Historical data, indicators, two rule strategies, `daytrader scan` CLI.
- **Phase 2: Backtest & ML.** Backtester, triple-barrier labels, features, walk-forward training, SHAP.
- **Research: find an edge.** Diagnose why nothing is profitable after costs and fix it before building more product. See [docs/RESEARCH.md](docs/RESEARCH.md).
- **Phase 3: Proposal engine.** Risk engine, Ollama explainer, proposal store, live scanning loop.
- **Phase 4: Dashboard & execution.** FastAPI + websocket API, React dashboard, approval flow, Alpaca paper orders.
- **Phase 5: Alerts.** Gmail email notifications.
- **Phase 6: Operations.** Position monitoring, end-of-day flatten, performance stats, journaling.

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
```

## Layout

```
backend/daytrader/
  config.py          settings from .env
  data/              Alpaca historical + live data
  indicators.py      causal intraday indicators
  strategies/        rule strategies and the decision-trail model
  cli.py             `daytrader` command
frontend/            React dashboard (Phase 4)
docs/ARCHITECTURE.md design notes
```
