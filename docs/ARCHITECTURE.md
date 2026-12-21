# dayTrader — human-in-the-loop trade recommender

## Context
Goal: a bot that scans US stocks during market hours, proposes candidate day trades, and shows a human trader
*why* (full decision trail). The trader approves/rejects on a dashboard; approved trades go to the broker.
Constraints from the user: completely free to run; Alpaca; rules + ML from the start; local LLM (Ollama)
writes the explanation; web dashboard + Gmail email alerts; Python backend + React frontend.
Project folder is empty — greenfield. Machine: 32 GB RAM, Intel Arc 140V, Python 3.14 (use uv-managed 3.12
for LightGBM/SHAP wheel support), Node 24, git. Ollama not installed yet.

## Key design decisions
- **Fake money only (paper trading), by design.** No real-money mode exists. `broker.py` is the only module that creates an Alpaca trading client and always uses `paper=True`; live keys (prefix `AK`) are refused; a test enforces both. The dashboard shows a permanent PAPER TRADING banner.
- **Pipeline:** market data → rule strategies find setups (each emits a list of checks with values) →
  ML meta-model scores each setup (P(hit target before stop)), with SHAP top contributors →
  risk engine sizes/blocks → Ollama writes a rationale from the structured trail (LLM explains, never decides) →
  proposal saved + pushed to dashboard + emailed → trader approves → re-validate price → Alpaca bracket order.
- **ML = meta-labeling:** train on historical setups the rules generated, label with triple barrier
  (target/stop/time). LightGBM, walk-forward CV. ML acts as filter + ranker.
- **Data:** Alpaca free plan — real-time IEX websocket (~30 symbol limit → watchlist of ~25 liquid tickers);
  historical SIP bars (free when >15 min old) for backtest/training.
- **Store:** SQLite + SQLAlchemy. Proposal state machine:
  PROPOSED → APPROVED | REJECTED | EXPIRED → SUBMITTED → FILLED → CLOSED (or CANCELLED).
- **Starter strategies:** Opening Range Breakout, VWAP mean reversion.

## Layout
```
backend/daytrader/
  config.py            settings from .env (pydantic-settings)
  data/                alpaca historical + live stream, bar cache (parquet)
  indicators.py        VWAP, ATR, RSI, rel. volume, opening range
  strategies/          base.py (Strategy, Check, Setup), orb.py, vwap_reversion.py
  ml/                  features.py, labeling.py, train.py, model.py (score + SHAP)
  risk.py              sizing, max daily loss, max positions, PDT awareness, EOD flatten
  explain/ollama.py    rationale generation
  proposals/           models (SQLAlchemy), service (state machine), engine (live loop)
  broker.py            paper-only Alpaca trading client (single entry point)
  execution/alpaca.py  bracket orders, order/position sync (via broker.py)
  notify/email.py      Gmail SMTP (app password)
  backtest.py          replay history through same strategy+ML+risk code
  api/                 FastAPI REST + websocket
frontend/              Vite + React + TS, lightweight-charts
```

## Phases
0. Scaffold: git, uv project, .env.example, README with account setup (Alpaca paper keys, Ollama, Gmail app password).
1. Data + indicators + strategies with decision trail; CLI scan prints setups. Unit tests with synthetic bars.
2. Backtester + ML pipeline (labels, features, walk-forward training, SHAP); saved model.
3. Risk engine, Ollama explainer, proposal service + SQLite, live engine loop.
4. FastAPI + React dashboard: live feed, proposal detail (chart w/ entry/stop/target, checks table, ML score + SHAP,
   rationale, risk), approve/reject, positions/orders, history. Alpaca paper execution.
5. Email alerts. 6. Position monitoring, EOD flatten, performance stats.

## Verification
- pytest per module (synthetic bars make strategy/label tests deterministic).
- Phase 1: `daytrader scan --date <past date>` prints setups with checks against real Alpaca history.
- Phase 2: `daytrader train` reports walk-forward AUC / precision vs. baseline; `daytrader backtest` metrics.
- Phase 4: run backend + frontend in a replay mode, approve a proposal, confirm paper order appears in Alpaca.
