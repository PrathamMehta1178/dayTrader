# Demo: one trading day, screen by screen

This tour replays a real past session, **Friday, May 15, 2026**, through the same engine that runs live, then
opens the dashboard on the result. Everything below is a screenshot of the real app. Nothing was mocked up.

![The whole tour in 30 seconds](img/demo.gif)

> **Two things were set up for the demo, and you should know about them.**
>
> 1. **The model was overruled.** No strategy has passed the research bar (see
>    [RESEARCH_SUMMARY.md](RESEARCH_SUMMARY.md)), so by default every setup is a *shadow* signal: logged, never
>    offered. For this demo the opening-range breakout (ORB) strategy was switched on for testing, and the model's
>    threshold was lowered from +0.2R to −1.0R. The model actually scored every ORB setup that day as a loser
>    (−0.40R to −0.82R), and with the real settings it would have blocked all three proposals you see here.
> 2. **One proposal was reopened.** A proposal lives for 5 minutes. In a replay nobody approves it in time, so all
>    three had expired. Proposal #3 (XOM) was put back to *proposed* in the scratch database so the approve step
>    could be shown.
>
> Approving was done with order execution switched off. It could not have sent an order.

## 1. The feed

The feed is what a trader watches during the day. Each card is one trade plan: the stock, the direction, entry,
stop, target, size, the model's score, and a countdown to expiry. The engine has a **daily budget of 3**, so only
the first three setups to pass every gate are offered. Here those are AVGO and NVDA (short) and XOM (long).

![The feed with one pending proposal](img/demo_feed.png)

Tick **Show shadow signals** and the feed shows everything else the engine saw that day: 24 setups that failed a
gate, each with the reason. Most are `vwap_reversion` setups that are not enabled. A few are ORB setups that came
after the budget of 3 was used up.

![The feed with shadow signals](img/demo_feed_shadow.png)

## 2. One proposal, with its full trail

Clicking a card opens the proposal. The point of this page is that **nothing is a black box**. Every number that
led to the plan is here.

![Proposal detail](img/demo_detail.png)

Top to bottom (full page below):

- **Chart.** One-minute candles for the session. Entry, stop and target lines are drawn on it, along with the
  opening range (the first 15 minutes' high and low) and VWAP, and the moment the setup fired is marked.
- **Rationale.** A short explanation written by the local LLM (Ollama). It may only restate numbers from the
  trail: a validator rejects any number it can't find there, and a fixed template is used instead.
- **Strategy checks.** Every rule that had to pass, with the actual value next to the threshold. For ORB: the
  breakout, the time window, relative volume, which side of VWAP the price is on, and the width of the range.
- **ML score.** The model's estimate of the trade's net result in R, which is the plan's risk (entry to stop) after
  trading costs. Next to it are the top feature contributions (SHAP), showing what pushed the score up or down.
- **Risk checks and sizing.** The account-level limits (daily loss, open positions, time to close, exposure), then
  the arithmetic for the share count. The risk budget is 0.5% of equity. The binding limit here was the cap on
  position value, which is 25% of equity.
- **Audit trail.** Every status change, with who made it.

![The full trail](img/demo_trail.png)

## 3. Approving

**Approve…** opens a confirmation. You can take fewer shares than the risk-sized amount, and the maximum loss
updates as you type.

![Approve dialog](img/demo_approve.png)

## 4. The plan is re-checked before anything is sent

Approval doesn't send the order straight away. The server checks the plan again against the live market:

- Is the price fresh?
- Has it moved too far from the planned entry (more than 0.25R)?
- Has it already hit the stop or the target?
- Do the risk limits still allow it?
- Is it before the 15:50 ET approval cutoff?

These screenshots were taken on December 25, seven months after the replayed day, with the market closed. So the
re-check refuses, and it gives every reason: the market is closed, the price is stale, and XOM has already passed
the target. The proposal is marked expired and no order is placed. Live, the same thing protects you from
approving a plan that has gone stale while you were reading it.

![Approval refused by revalidation](img/demo_refused.png)

When the re-check passes, the server sends a bracket order to the Alpaca **paper** account. A bracket is the entry
plus a stop and a target that cancel each other. A background task then follows the order until it is filled and
closed.

## 5. Shadow signals keep their trail too

A shadow signal has the same page, but it can never be approved. The panel says why it wasn't offered. For
example, this MSFT breakout was a clean +1.97R winner on paper, but it came after the day's budget of 3 was
used up:

![A shadow signal](img/demo_shadow.png)

## 6. Journal and stats

The journal records every proposal, traded or not. After the session it works out what each untraded plan
*would* have done, using the same fill and cost model as the research. The shadow signals become a forward test
that grows every day.

![Journal and stats](img/demo_journal.png)

For this one day the three offered ORB plans were a mixed bag. XOM hit its time exit at +1.15R, while AVGO and
NVDA were stopped out at −1.07R each. Across all 27 setups, the five ORB setups averaged +0.29R and the 22 VWAP
reversion setups averaged −0.26R. One day says nothing about an edge; the research ran on ten years.

## 7. Positions and orders

The broker page shows the Alpaca paper account: balances, positions, orders, and which of them dayTrader placed.
This screenshot is the real paper account on the day it was taken. The one SPY share is left over from an
end-of-day close-out test. It is fake money, as the banner on every page says.

![Positions and orders](img/demo_broker.png)

## 8. The email alert

Each new proposal can also go out by email (Gmail SMTP with an app password). Approving always happens on the
dashboard, never by replying to the email. Without SMTP settings, emails are written to `backend/outbox/` instead.
This one is from the outbox, so the addresses are placeholders.

![Proposal email](img/demo_email.png)

## Reproduce it

You need the setup from the [README](../README.md#quick-start): Alpaca paper keys in `.env`, or bars already
cached. Ollama is optional; without it you get the template explanation.

```bash
cd backend

# 1. Replay May 15, 2026 into a scratch database (ORB enabled for testing, model threshold -1.0R)
uv run python scripts/demo_replay.py --db sqlite:///demo.db --date 2026-05-15

# 2. Reopen one proposal so there is something to approve (they expire after 5 minutes)
uv run python scripts/demo_replay.py --db sqlite:///demo.db --reopen 3

# 3. Serve that database with orders, end-of-day flatten and email switched off
DATABASE_URL=sqlite:///demo.db EXECUTION_ENABLED=false EOD_FLATTEN_ENABLED=false NOTIFY_ENABLED=false \
  uv run daytrader serve

# 4. In another terminal, start the dashboard and open http://localhost:5173
cd ../frontend && npm install && npm run dev
```

For a replay with the real settings, which gives no proposals because every setup is shadow, use the CLI:
`uv run daytrader replay --date 2026-05-15 --db sqlite:///replay.db`.

To see where every piece of this lives in the code, read [ARCHITECTURE.md](ARCHITECTURE.md).
