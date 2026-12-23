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

## 3. Ollama (local LLM, explanations)

Every proposal (and every shadow signal) gets a short plain-English rationale plus a "Risks to watch"
list, written by a local model from the proposal's decision trail. The model only restates the trail:
any answer containing a number that is not in the trail, or a prediction, is rejected and a
deterministic template is used instead. The dashboard tags each rationale **LLM** or **template**.

1. Install from https://ollama.com/download. It runs in the background on `http://localhost:11434`.
2. Pull the model and check it answers:
   ```bash
   ollama pull qwen2.5:7b
   ollama run qwen2.5:7b "Say hi in five words"
   ```
3. Defaults in `.env` (`OLLAMA_URL`, `OLLAMA_MODEL`) already match.
4. Check it on a real proposal (replay a past day, then explain one of its proposals):
   ```bash
   cd backend
   uv run daytrader replay --date 2026-05-15 --symbols MSFT --explain   # writes backend/replay.db
   uv run daytrader explain 1 --db sqlite:///replay.db           # re-explain one proposal
   uv run daytrader explain 1 --db sqlite:///replay.db --template   # what the fallback looks like
   ```

A 7B model needs about 5 GB of RAM. Without a supported GPU it runs on the CPU: measured on the
development laptop (CPU only), qwen2.5:7b writes about 4 tokens/s, so one explanation takes roughly
30-60 s. That is fine because explanations run in the background and never hold up a proposal. The
new-proposal email does not wait for it by default (`NOTIFY_EXPLAIN_WAIT_S=0`): it goes out within a
few seconds with the template explanation, and the LLM version appears on the dashboard when ready.
With a GPU (explanations in a few seconds) set `NOTIFY_EXPLAIN_WAIT_S=15` to get the LLM text by email.
For faster explanations try `OLLAMA_MODEL=qwen2.5:3b` (`ollama pull qwen2.5:3b`). If Ollama is not
running, everything still works: rationales are written from the template and the log says why.

Settings: `EXPLAIN_ENABLED` (default true), `EXPLAIN_TIMEOUT_S` (default 120).

## 4. Gmail alerts

dayTrader emails you when there is a new proposal to review (with the explanation, entry/stop/target,
max loss and a link to its dashboard page), when a trade is filled, closed (with P&L), cancelled or
expires, and an end-of-day summary at 16:10 ET. Approving still happens on the dashboard only.

Until you add Gmail credentials nothing is sent: every email is written to `backend/outbox/`
(gitignored) as an `.eml` file and an `.html` file you can open in a browser.

1. Turn on **2-Step Verification** for the Google account: https://myaccount.google.com/security
   (App passwords only exist once 2-Step Verification is on.)
2. Create an **App password**: https://myaccount.google.com/apppasswords. Name it "dayTrader" and
   copy the 16-character password Google shows (it is only shown once).
3. Put it in `.env` (in the repo root, next to `.env.example`):
   ```
   SMTP_USER=you@gmail.com
   SMTP_APP_PASSWORD=abcd efgh ijkl mnop
   ALERT_TO=you@gmail.com
   ```
   Use the app password, not your normal Google password. Spaces are fine. `ALERT_TO` defaults to
   `SMTP_USER`. `.env` is gitignored: never commit it, paste it into an issue, or share it.
4. Send a test email:
   ```bash
   cd backend
   uv run daytrader notify test
   ```
   It prints the transport: `smtp (smtp.gmail.com:587)` once credentials are set, or `outbox (...)`
   without them. A failed login prints an error and keeps a copy in `backend/outbox/` marked `FAILED`.
   To revoke access later, delete the app password on the same Google page.

Other commands: `uv run daytrader notify eod --date 2026-05-15` (summary for a day now) and
`uv run daytrader notify proposal 12` (preview the email for proposal 12).

Settings (all optional, see `.env.example`):

| Setting | Default | Meaning |
|---|---|---|
| `NOTIFY_ENABLED` | true | Master switch for emails |
| `NOTIFY_EVENTS` | PROPOSED,FILLED,CLOSED,CANCELLED,EXPIRED | Which statuses send an email (APPROVED, REJECTED, SUBMITTED are possible too) |
| `NOTIFY_SHADOW` | false | Also email shadow signals (noisy: shadow mode is the norm today) |
| `NOTIFY_RATE_LIMIT` / `NOTIFY_RATE_WINDOW_S` | 8 / 600 | At most 8 emails per 10 minutes; the rest go out as one digest |
| `NOTIFY_EOD_TIME` | 16:10 | End-of-day summary time (ET), weekdays with activity |
| `NOTIFY_EXPLAIN_WAIT_S` | 0 | How long a new-proposal email waits for the LLM before using the template |
| `DASHBOARD_URL` | http://localhost:5173 | Base of the links in emails |

Every email is logged in the `notifications` table, keyed so the same alert is never sent twice
(also across restarts).

## 5. Run it

Three terminals (the engine only needs to run during market hours):

```bash
# 1. API + explanations + email alerts, on http://127.0.0.1:8000
cd backend
uv run daytrader serve

# 2. Dashboard on http://localhost:5173
cd frontend
npm install        # first time only
npm run dev

# 3. Live engine on the IEX stream (shadow mode until a strategy is enabled)
cd backend
uv run daytrader engine
```

`serve` follows the proposal store: new proposals are explained and emailed, trade events and the
end-of-day summary are emailed. If you run the engine without the API, run `uv run daytrader alerts`
instead to get explanations and emails; never run `serve` and `alerts` on the same database at once.

Keep `serve` running through the close: it flattens dayTrader's paper positions before the bell and
reconciles the database with the paper account. If it was down at 15:55 ET, start it before 16:00 and it
flattens on its first check; after the close, the positions page shows "held overnight" and you get an
alert, so close them yourself the next morning.

| Setting | Default | Meaning |
|---|---|---|
| `EOD_FLATTEN_ENABLED` | true | Close dayTrader's positions before the close (bracket legs are `day` orders) |
| `EOD_FLATTEN_MINUTES_BEFORE_CLOSE` | 5 | 15:55 ET; on a half day (13:00 close) 12:55 |
| `EOD_APPROVAL_CUTOFF_MINUTES_BEFORE_CLOSE` | 10 | Approvals are refused (the proposal expires) from 15:50 ET |
| `EOD_CHECK_SECONDS` | 15 | How often the flatten clock is checked |
| `RECONCILE_SECONDS` | 60 | DB vs paper account check (also once at startup) |

To try the whole flow outside market hours, replay a past day into a separate database:

```bash
cd backend
DATABASE_URL=sqlite:///replay.db uv run daytrader serve                       # terminal 1
uv run daytrader replay --date 2026-05-15 --symbols MSFT --enable orb --model none --speed 60   # terminal 2
```

`--enable orb --model none` is for testing only: it treats the strategy as live and skips the model
gate, so the replay makes real proposals (and therefore new-proposal emails) instead of shadow signals.

## 6. Dashboard login

Only the trader should be able to approve trades. Put a password in `.env`:

```
DASHBOARD_PASSWORD=pick-a-long-passphrase
SESSION_SECRET=any-long-random-string     # optional: keeps you logged in across restarts
SESSION_HOURS=12                          # optional: how long a login lasts
```

Restart `daytrader serve` and the dashboard shows a login page. The session is an HttpOnly,
SameSite=Strict cookie signed by the server; changing the password logs every browser out, and "Sign
out" ends the session. Every `/api` route and the live websocket need it. Requests that change
something (approve, reject, close a position, journal notes) must also come from the dashboard's own
origin, so another website cannot send them through your browser. Five wrong passwords in five minutes
lock logins from that address for a few minutes.

Without `DASHBOARD_PASSWORD` there is no login. That is fine on your own computer: the header shows
"No auth (localhost only)" and the API refuses requests from other machines. `daytrader serve --host
0.0.0.0` (or any non-localhost address) refuses to start until a password is set. If you open the
dashboard from another device on your LAN (`npm run dev -- --host`), set a password and set
`DASHBOARD_URL` to the address you use (e.g. `http://192.168.1.20:5173`), which is the origin allowed
to send approvals. Plain HTTP on a LAN can be sniffed; use it only on a network you trust.

## 7. Run the tests

```bash
cd backend
uv run pytest          # never calls Ollama or Gmail: both are mocked

cd ../frontend
npm test
npm run build
```
