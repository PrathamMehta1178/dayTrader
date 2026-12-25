"""Build the database behind docs/DEMO.md.

Same as `daytrader replay --enable orb --explain`, with two demo-only changes:

* The model threshold is lowered to -1.0R. On this day the model scored every ORB setup below its
  0.2R bar, so with the real threshold everything is SHADOW and there is nothing to approve. Lowering
  it, rather than passing --model none, keeps the ML score and SHAP panel on the proposals.
* `--reopen ID` puts one expired proposal back to PROPOSED with a fresh 3-hour expiry. In a replay
  nobody approves within the 5-minute TTL, so every proposal has expired by the time you look.

It only writes to the scratch database you pass. It never touches the live database or the broker.

    cd backend
    uv run python scripts/demo_replay.py --db sqlite:///demo.db --date 2026-05-15
    uv run python scripts/demo_replay.py --db sqlite:///demo.db --reopen 3   # later, before approving
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone

from sqlalchemy import text

from daytrader import proposals as P
from daytrader.config import get_settings
from daytrader.engine import EngineConfig, StubAccount, run_replay
from daytrader.explain import OllamaClient, explain_and_store
from daytrader.proposals.db import demo_rewrite
from daytrader.proposals.models import Base


def replay(db: str, day: date) -> None:
    engine = P.init_db(db)
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    cfg = replace(EngineConfig.from_settings(), enabled_for_live=frozenset({"orb"}), min_score=-1.0)
    eng = run_replay(day, get_settings().symbols, cfg, speed=0, account=StubAccount(equity=100_000, buying_power=200_000))
    for d in eng.decisions:
        print(d.line())
    client = OllamaClient.from_settings()  # falls back to the template if Ollama is not running
    for d in eng.decisions:
        if d.status == "PROPOSED":
            e = explain_and_store(d.proposal_id, client, force=True, publish=False)
            print(f"#{d.proposal_id} explained via {e.source if e else None}")


def reopen(db: str, proposal_id: int) -> None:
    engine = P.init_db(db)
    expires = (datetime.now(timezone.utc) + timedelta(hours=3)).replace(tzinfo=None)
    with engine.begin() as c:
        n = c.execute(
            text("UPDATE proposals SET status='PROPOSED', expires_at=:e, decided_at=NULL, reject_reason=NULL "
                 "WHERE id=:i AND status='EXPIRED'"),
            {"e": expires, "i": proposal_id},
        ).rowcount
        with demo_rewrite(c):
            c.execute(text("DELETE FROM audit_events WHERE proposal_id=:i AND to_status != 'PROPOSED'"), {"i": proposal_id})
    print(f"reopened #{proposal_id}" if n else f"#{proposal_id} is not EXPIRED; nothing changed")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--db", required=True, help="scratch database URL, e.g. sqlite:///demo.db")
    ap.add_argument("--date", type=date.fromisoformat, help="session to replay, YYYY-MM-DD")
    ap.add_argument("--reopen", type=int, help="put this EXPIRED proposal back to PROPOSED")
    a = ap.parse_args()
    if a.db == get_settings().database_url:
        raise SystemExit("refusing to write to the live DATABASE_URL; pass a scratch database")
    if a.date:
        replay(a.db, a.date)
    if a.reopen:
        reopen(a.db, a.reopen)
    if not (a.date or a.reopen):
        ap.error("pass --date, --reopen or both")


if __name__ == "__main__":
    main()
