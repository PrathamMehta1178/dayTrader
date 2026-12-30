# dayTrader

[![CI](https://github.com/PrathamMehta1178/dayTrader/actions/workflows/ci.yml/badge.svg)](https://github.com/PrathamMehta1178/dayTrader/actions/workflows/ci.yml)

**A day-trading assistant that shows its work.** During market hours it watches US stocks and proposes trades. For
each one it shows the full decision trail: which rules fired and with what numbers, what the ML model expects after
costs and why, how the position was sized, and a plain-English explanation. **A human approves or rejects every
trade.** Only approved trades go to the broker, and only to a paper (fake-money) account.

![Proposal detail: chart, checks, model, sizing, rationale](docs/img/demo_detail.png)

> **Fake money only, by design.** dayTrader trades exclusively in an Alpaca *paper* account: a simulated balance that
> fills against real market prices. There is no real-money setting, live API keys are refused at startup, and tests
> fail if any code could create a non-paper client. Nothing here is financial advice.

## Where it stands

- **The product is complete and runs end to end:** live engine, replay, dashboard, approval with a price re-check,
  paper bracket orders, end-of-day flatten, broker reconciliation, local-LLM explanations, email alerts, a journal
  and login. More than 530 backend and about 50 frontend tests; CI on every pull request.
- **The research verdict is honest: no strategy has a net edge after trading costs.** Eleven pre-registered research
  rounds tested stops, filters, new strategies, machine learning, longer holds, ten years of the full S&P 500,
  "stocks in play", a quant-style ranked basket and linked stocks. Each either lost money after costs, turned out to be
  market drift or missed the bar set in advance. So the engine runs every strategy in **shadow mode**: it records what it would have proposed and
  scores it later, which makes every trading day a forward test.

| Round | Idea tested | Result |
|---|---|---|
| Start | Opening Range Breakout (ORB) + VWAP reversion, 109 names | -0.14R a trade after costs |
| R1-R3 | Better stops and exits, entry filters, new strategies | All about 0 before costs, negative after |
| R4, R7 | Machine learning to grade or find trades | No skill beyond picking a strategy; AUC 0.49 |
| R6, R6b | Hold for days instead of minutes | RSI(2) dips looked good (+63 bps), but it was the market rising |
| R8 | Full S&P 500, 2016-2023, per-sector tuning | ORB lost money in every year and sector |
| R9 | Only "stocks in play" (news, gaps, volume) | Earnings drift real in 2016-21, reversed after |
| R10 | Rank all 500 stocks daily, long/short basket | Signals real, baskets lose after costs |
| R11 | Stocks that move together, plus pairs trading | No signal passed; pairs slightly positive but missed the bar |
| R12 | Index momentum, and bigger bets on the strongest trades | QQQ positive in every period but recently weak; stock filters failed |
| R13 | Holding losers until they recover | 99% win rate, but far behind owning the market |
| R14 | Telling by 10:00 which days QQQ momentum will pay | Inputs predict how big the move is, not its direction; filtering and sizing failed |
| R15 | What our trades really cost, from real bid and ask prices | Single stocks cost 1.3-2.8x the assumed amount; QQQ about as assumed; no result changes |

Read the plain-English story in **[docs/RESEARCH_SUMMARY.md](docs/RESEARCH_SUMMARY.md)**.

## How a trade flows

```mermaid
flowchart TD
    A[1-min bars from Alpaca] --> B[Rule strategies: ORB, VWAP<br/>every check recorded]
    B --> C{"Gates: strategy enabled?<br/>ML expected R, risk limits, 3 a day"}
    C -- fail --> S[SHADOW: logged, scored later]
    C -- pass --> D[Proposal + LLM rationale + email]
    D --> E[Trader reviews on the dashboard]
    E -- reject --> R[REJECTED]
    E -- approve --> F[Re-check price and risk]
    F -- stale --> X[EXPIRED]
    F -- ok --> G[Paper bracket order: entry, stop, target]
    G --> H[Fill, exit, or 15:55 flatten]
```

1. **Rule strategies** watch 1-minute bars. A setup appears only when every rule passes, and each rule records its
   actual value and threshold.
2. **Four gates:** the strategy must be enabled (none is, so far), the ML model's expected result after costs must
   clear its threshold, risk limits must pass (0.5% of equity at risk, 2% daily loss limit, 3 positions, borrow and
   halt checks), and at most 3 proposals go out per day.
3. **The local LLM** (Ollama) turns the trail into a short explanation. A validator rejects any number that isn't
   in the trail. It explains; it never decides.
4. **The trader decides** on the dashboard (the email alert links to it), optionally for fewer shares.
5. **Approval re-checks** the live price. If it has moved too far, through the stop or to the target, the proposal
   expires instead of trading.
6. **A paper bracket order** goes to Alpaca. Everything is closed by 15:55 ET.

More detail, with every module and file: **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**.

## See it in action

**[docs/DEMO.md](docs/DEMO.md)** walks through a real past session (May 15, 2026) screen by screen: the live feed,
a proposal's full trail, the approve dialog, what happens when a plan has gone stale, the journal, and the email
alert. Every command to reproduce it is included.

![Demo](docs/img/demo.gif)

## Quick start

Needs [uv](https://docs.astral.sh/uv/), Node 22.12+, and a free [Alpaca](https://alpaca.markets) paper account.
[Ollama](https://ollama.com) and a Gmail app password are optional. The full guide is
**[docs/SETUP.md](docs/SETUP.md)**.

```bash
cp .env.example .env                 # add your Alpaca PAPER keys
cd backend && uv sync && uv run pytest

# replay a past day through the real engine into a scratch database
uv run daytrader replay --date 2026-05-15 --db sqlite:///replay.db

# terminal 1: API (+ explanations, alerts, execution) on http://127.0.0.1:8000
DATABASE_URL=sqlite:///replay.db uv run daytrader serve
# terminal 2: dashboard on http://localhost:5173
cd frontend && npm install && npm run dev
```

During market hours, `uv run daytrader engine` runs the live engine on the IEX stream, and `daytrader serve` serves
the dashboard. Other commands: `daytrader scan` (setups on a past day), `backtest`, `train`, `notify test`,
`research list`. Run `uv run daytrader --help` for the full list.

## Operating notes

- **Approving** fetches the latest trade and re-checks the plan. If the price went through the stop, reached the
  target, or moved more than 0.25R from the entry, the proposal expires. If a risk limit fails now, it stays pending
  with the reason shown. Otherwise a bracket order (limit entry, stop-loss and take-profit legs) goes to the paper
  account, an unfilled entry is cancelled after 15 minutes, and order sync (every 5 s) records fills, exits and P&L.
  `EXECUTION_ENABLED=false` keeps the re-check but sends no orders.
- **End of day:** approvals stop at 15:50 ET and everything is flattened at 15:55 ET. Both are timed from Alpaca's
  clock, so half days move with it. The database is reconciled with the broker at startup and every minute.
- **Login:** set `DASHBOARD_PASSWORD` to require one. Without it, the API answers only this computer.
- **Emails** go to `backend/outbox/` until Gmail is configured ([setup](docs/SETUP.md#4-gmail-alerts)).
- **Shadow signals** show in the feed with "Show shadow signals" ticked. They can be inspected, never approved.

## Everything is free

| Need | Tool |
|---|---|
| Broker + market data | [Alpaca](https://alpaca.markets) paper account: real-time IEX, historical SIP |
| ML | LightGBM, scikit-learn, SHAP |
| Explanations | [Ollama](https://ollama.com) running locally (`qwen2.5:7b`) |
| Alerts | Gmail SMTP with an app password |
| Storage | SQLite |

## Docs

| Doc | For |
|---|---|
| [DEMO.md](docs/DEMO.md) | A guided tour of the app on a real past day |
| [ARCHITECTURE.md](docs/ARCHITECTURE.md) | How it's built: components, the trading day, the proposal lifecycle, paper-only safety |
| [RESEARCH_SUMMARY.md](docs/RESEARCH_SUMMARY.md) | What fourteen research rounds found, in plain English, with charts |
| [RESEARCH.md](docs/RESEARCH.md) | The full lab notebook: protocol, pre-registrations, every result |
| [SETUP.md](docs/SETUP.md) | Alpaca keys, Ollama, Gmail app password, login |

Work is tracked in [milestones](https://github.com/PrathamMehta1178/dayTrader/milestones) and on the
[project board](https://github.com/users/PrathamMehta1178/projects/1).

## Layout

```
backend/daytrader/   engine, strategies, ML, risk, proposals, execution, API, research (see ARCHITECTURE.md)
backend/tests/       pytest suite (Alpaca always mocked)
backend/scripts/     dev helpers (seed_demo.py: demo proposals for the dashboard)
frontend/            React dashboard: Vite + TypeScript, lightweight-charts
docs/                the docs above, charts and screenshots in docs/img/
```
