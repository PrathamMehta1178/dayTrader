"""Insert a few DEMO proposals so the dashboard can be tried outside market hours.

    cd backend
    uv run python scripts/seed_demo.py                 # 3 demo proposals + 1 shadow signal
    uv run python scripts/seed_demo.py --drip 8        # one every 8 s (watch the feed update live)
    uv run python scripts/seed_demo.py --clear         # delete earlier demo proposals first

Everything this writes is marked as demo: actor "demo-seed", model_version "demo", and
a rationale that starts with "DEMO DATA". Setups come from the real strategies run on
cached historical bars (default 2026-05-15) when the cache has them, so the chart and
the checks are real; the ML block is made up. Expiry is pushed to now + --ttl minutes so
the proposals can be approved or rejected in the UI. Approving only changes the status:
nothing is sent to any broker.

Uses the same database as `daytrader serve` (DATABASE_URL / backend/daytrader.db) unless
--db is given. If the bar cache lives elsewhere (e.g. another checkout), set CACHE_DIR.
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pandas as pd
from sqlalchemy import delete, select, update

from daytrader import proposals as P
from daytrader.proposals.db import init_db, session_scope
from daytrader.proposals.models import AuditEvent, Order, Proposal
from daytrader.risk import AccountState, RiskConfig, evaluate
from daytrader.strategies.base import Check, Setup

NY = ZoneInfo("America/New_York")
DEMO_VERSION = "demo"
ACTOR = "demo-seed"


def real_setups(symbol: str, day: date) -> list[Setup]:
    """Setups the real strategies find on cached bars; [] if bars are unavailable."""
    try:
        from daytrader.cli import scan_day

        return scan_day(symbol, day)
    except Exception as e:  # no cache and no keys, network, ...
        print(f"  {symbol}: no cached bars for {day} ({type(e).__name__}: {e}); using a synthetic setup")
        return []


def synthetic_setup(symbol: str, day: date, minute: int) -> Setup:
    ts = pd.Timestamp(datetime.combine(day, datetime.min.time()), tz=NY) + pd.Timedelta(hours=9, minutes=30 + minute)
    entry = 100.0 + minute / 10
    return Setup(
        symbol, "orb", "long", ts, entry, entry - 1.0, entry + 2.0,
        checks=[
            Check("demo_breakout", True, round(entry, 2), f"> {entry - 0.3:.2f}", "synthetic demo setup (no cached bars)"),
            Check("demo_rel_volume", True, 2.1, ">= 1.5", ""),
        ],
        features={"rel_volume": 2.1, "rsi": 58.0, "or_high": entry - 0.3, "or_low": entry - 1.4},
    )  # fmt: skip


def demo_ml(setup: Setup) -> dict:
    feats = setup.features or {}
    picks = [k for k in ("rel_volume", "rsi", "atr_pct", "dist_vwap_atr", "or_range_atr", "minute_of_day") if k in feats]
    picks = (picks + [k for k in feats if k not in picks])[:6]
    contributions = [
        {"feature": k, "label": f"{k} (demo)", "value": float(feats[k]), "contribution": round((0.18 - 0.07 * i) * (1 if i % 2 == 0 else -0.6), 3)}
        for i, k in enumerate(picks)
    ]
    return {
        "probability": 0.41,
        "expected_r": 0.12,
        "threshold": 0.05,
        "passed": True,
        "model_version": DEMO_VERSION,
        "contributions": contributions,
        "base_value": -0.35,
        "score": 0.12,
        "note": "DEMO: made-up ML output, not from a trained model",
    }


def insert(setup: Setup, ttl_minutes: float, shadow: bool = False) -> int:
    made_at = setup.timestamp.tz_convert(timezone.utc).to_pydatetime()
    account = AccountState(equity=100_000.0, buying_power=400_000.0)
    close = pd.Timestamp(datetime.combine(made_at.astimezone(NY).date(), datetime.min.time()), tz=NY) + pd.Timedelta(hours=16)
    minutes_to_close = (close - pd.Timestamp(made_at)).total_seconds() / 60
    dec = evaluate(setup, account, made_at, minutes_to_close, RiskConfig())
    if not dec.approved:
        print(f"  {setup.symbol}: risk engine blocked the setup ({dec.block_reasons}); skipped")
        return 0
    with session_scope() as s:
        p = P.create_from_setup(setup, dec, ml=demo_ml(setup), ttl_minutes=ttl_minutes, now=made_at, actor=ACTOR, session=s)
        # demo only: keep it decidable for a while even though the setup is historical
        p.expires_at = datetime.now(timezone.utc) + timedelta(minutes=ttl_minutes)
        p.rationale = (
            f"DEMO DATA (seed script, not the live engine). {setup.symbol} {setup.side} via {setup.strategy} "
            f"at {setup.timestamp:%H:%M} ET on {setup.timestamp:%Y-%m-%d}: entry {setup.entry:.2f}, stop {setup.stop:.2f}, "
            f"target {setup.target:.2f}. All strategy and risk checks passed; the ML numbers are made up."
        )
        s.flush()
        if shadow:  # what a parallel engine branch writes for research-only signals
            s.execute(update(Proposal).where(Proposal.id == p.id).values(status="SHADOW"))
            s.add(AuditEvent(proposal_id=p.id, at=datetime.now(timezone.utc), from_status="PROPOSED", to_status="SHADOW", actor=ACTOR, note="demo shadow signal"))
        s.flush()
        return p.id


def clear() -> int:
    with session_scope() as s:
        ids = list(s.scalars(select(Proposal.id).where(Proposal.model_version == DEMO_VERSION)))
        if ids:
            s.execute(delete(AuditEvent).where(AuditEvent.proposal_id.in_(ids)))
            s.execute(delete(Order).where(Order.proposal_id.in_(ids)))
            s.execute(delete(Proposal).where(Proposal.id.in_(ids)))
        return len(ids)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", default="2026-05-15", help="session to take setups from (YYYY-MM-DD)")
    ap.add_argument("--symbols", default="AAPL,NVDA,TSLA,AMD,META", help="symbols to scan, comma-separated")
    ap.add_argument("--count", type=int, default=3, help="how many tradable demo proposals")
    ap.add_argument("--no-shadow", action="store_true", help="skip the demo SHADOW signal")
    ap.add_argument("--ttl", type=float, default=30, help="minutes until the demo proposals expire")
    ap.add_argument("--drip", type=float, default=0, help="seconds between inserts (0 = all at once)")
    ap.add_argument("--clear", action="store_true", help="delete earlier demo proposals first")
    ap.add_argument("--db", default=None, help="database URL (default: settings.database_url)")
    a = ap.parse_args(argv)

    init_db(a.db)
    if a.clear:
        print(f"deleted {clear()} earlier demo proposals")

    day = date.fromisoformat(a.date)
    want = a.count + (0 if a.no_shadow else 1)
    picked: list[Setup] = []
    for sym in [x.strip().upper() for x in a.symbols.split(",") if x.strip()]:
        found = real_setups(sym, day)
        if found:
            print(f"  {sym}: {len(found)} real setup(s) on {day}; using {found[0].strategy} at {found[0].timestamp:%H:%M} ET")
            picked.append(found[0])
        if len(picked) >= want:
            break
    i = 0
    while len(picked) < want:
        picked.append(synthetic_setup(["DEMO", "DEMOB", "DEMOC", "DEMOD"][i % 4], day, 20 + 7 * i))
        i += 1

    for n, setup in enumerate(picked):
        shadow = not a.no_shadow and n == len(picked) - 1
        if n and a.drip:
            time.sleep(a.drip)
        pid = insert(setup, a.ttl, shadow=shadow)
        if pid:
            print(f"inserted DEMO proposal #{pid}: {setup.symbol} {setup.side} {setup.strategy}{' [SHADOW]' if shadow else ''}")
    print("done. Open the dashboard (npm run dev in frontend/) to see them. Demo data only.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
