# Setup guide

Everything dayTrader needs is free. Expect about 20 minutes. All trading is fake money (Alpaca paper).

## 1. Tools

| Tool | Why | Install |
|---|---|---|
| git | source control | https://git-scm.com |
| uv | Python + dependencies (installs Python 3.12 for you) | https://docs.astral.sh/uv/getting-started/installation/ |
| Node.js 20+ | dashboard (Phase 4) | https://nodejs.org |
| Ollama | local LLM for trade explanations (Phase 3) | https://ollama.com/download |

```bash
git clone https://github.com/PrathamMehta1178/dayTrader.git
cd dayTrader
cp .env.example .env
```

## 2. Alpaca paper account (market data + fake-money orders)

1. Sign up at https://alpaca.markets. No deposit or funding is needed.
2. In the dashboard, make sure the account switcher at the top left says **Paper Trading**.
3. Open **API Keys** on the paper overview page and click **Generate New Keys**.
4. Put them in `.env`:
   ```
   ALPACA_API_KEY=PK...
   ALPACA_SECRET_KEY=...
   ```
   Paper keys start with `PK`. dayTrader refuses live keys (they start with `AK`).

The free plan gives real-time IEX data (websocket, about 30 symbols) and historical bars from all
exchanges, as long as they're more than 15 minutes old.

Check it works:

```bash
cd backend
uv sync
uv run daytrader scan --date 2026-12-18 --symbols AAPL,NVDA
```

(Pick any recent weekday that was a trading day.)

## 3. Ollama (local LLM)

1. Install from https://ollama.com/download. It runs in the background on `http://localhost:11434`.
2. Pull the model:
   ```bash
   ollama pull qwen2.5:7b
   ollama run qwen2.5:7b "Say hi in five words"
   ```
3. Defaults in `.env` (`OLLAMA_URL`, `OLLAMA_MODEL`) already match.

A 7B model needs about 5 GB of RAM. Without a supported GPU it runs on the CPU, which is slower
but fine for a few explanations a minute. If it's too slow, try `qwen2.5:3b` or `llama3.2:3b`.

## 4. Gmail alerts (Phase 5)

1. Turn on 2-Step Verification for the Google account: https://myaccount.google.com/security
2. Create an App Password: https://myaccount.google.com/apppasswords (name it "dayTrader").
3. Put it in `.env`:
   ```
   SMTP_USER=you@gmail.com
   SMTP_APP_PASSWORD=abcd efgh ijkl mnop
   ALERT_TO=you@gmail.com
   ```

Use the app password, not your normal password. `.env` is gitignored, so never commit it.

## 5. Run the tests

```bash
cd backend
uv run pytest
```
