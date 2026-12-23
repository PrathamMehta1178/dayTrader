from email import message_from_bytes, policy

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from daytrader import proposals as P
from daytrader.api import events
from daytrader.api.app import create_app
from daytrader.config import Settings
from daytrader.explain import ExplainWorker
from daytrader.followup import Followup
from daytrader.notify import Mailer, Notifier
from daytrader.proposals.db import make_engine
from daytrader.proposals.models import Base

from .alerts_helpers import GOOD, T0, client, new_proposal, ollama_ok


@pytest.fixture
def sf():
    engine = make_engine("sqlite://")
    Base.metadata.create_all(engine)
    yield sessionmaker(engine, expire_on_commit=False)
    engine.dispose()


@pytest.fixture(autouse=True)
def clean_bus():
    events.bus.reset()
    yield
    events.bus.reset()


def subjects(tmp_path):
    d = tmp_path / "outbox"
    files = sorted(d.glob("*.eml")) if d.exists() else []
    return [message_from_bytes(f.read_bytes(), policy=policy.default) for f in files]


def build(sf, tmp_path, explainer=True, **kw):
    w = ExplainWorker(client(ollama_ok(GOOD)), session_factory=sf, publish=False) if explainer else None
    n = Notifier(Mailer(outbox=tmp_path / "outbox"), session_factory=sf, dashboard_url="http://d", eod_time=None)
    return Followup(explainer=w, notifier=n, session_factory=sf, **kw)


def test_new_proposal_is_explained_then_emailed_with_the_explanation(sf, tmp_path):
    fu = build(sf, tmp_path, email_wait_s=30)  # e.g. a GPU machine: wait for the LLM
    fu.prime()
    with sf() as s:
        pid = new_proposal(s)
        shadow = new_proposal(s, symbol="MSFT", shadow="strategy_disabled: shadow mode")
    assert fu.tick() == 2
    fu.explainer.start()
    fu.explainer.drain(10)
    fu.explainer.stop()
    with sf() as s:
        assert P.get(pid, session=s).trail["explanation"]["source"] == "llm"
        assert P.get(shadow, session=s).rationale  # shadow rows are explained too
    [m] = subjects(tmp_path)  # only the PROPOSED one is emailed
    assert m["Subject"].startswith("[dayTrader] NEW proposal: BUY 250 AAPL")
    assert "Explanation (LLM):" in m.get_body(("plain",)).get_content()


def test_email_goes_out_with_the_template_if_the_llm_is_slow(sf, tmp_path):
    fu = build(sf, tmp_path, email_wait_s=0)  # explainer thread never started: "slow"
    fu.prime()
    with sf() as s:
        new_proposal(s)
    fu.tick()
    [m] = subjects(tmp_path)
    assert "Explanation (template):" in m.get_body(("plain",)).get_content()
    # the late explanation does not send a second email
    fu.explainer.start()
    fu.explainer.drain(10)
    fu.explainer.stop()
    assert len(subjects(tmp_path)) == 1


def test_every_transition_gets_its_email_even_within_one_poll(sf, tmp_path):
    fu = build(sf, tmp_path, explainer=False)
    with sf() as s:
        pid = new_proposal(s)
    fu.prime()  # creation already seen
    with sf() as s:
        P.approve(pid, "me", now=T0, session=s)
        P.mark_submitted(pid, "o-1", now=T0, session=s)
        P.mark_filled(pid, 100.0, 250, filled_at=T0, session=s)
        P.close(pid, 102.0, "target", closed_at=T0, session=s)
        s.commit()
    assert fu.tick() == 4
    assert fu.tick() == 0
    assert [m["Subject"] for m in subjects(tmp_path)] == [
        "[dayTrader] Filled: BUY 250 AAPL @ 100.00",
        "[dayTrader] Closed (target): AAPL +$500.00",
    ]


def test_prime_backfills_missing_explanations_and_skips_old_events(sf, tmp_path):
    fu = build(sf, tmp_path, clock=lambda: T0)
    with sf() as s:
        pid = new_proposal(s)
    fu.prime()
    assert fu.last_audit_id == 1
    fu.explainer.start()
    fu.explainer.drain(10)
    fu.explainer.stop()
    with sf() as s:
        assert P.get(pid, session=s).rationale
    assert fu.tick() == 0 and not subjects(tmp_path)  # no email flood for old proposals


def test_api_starts_and_stops_followup_only_when_asked(sf, tmp_path):
    settings = Settings(_env_file=None, outbox_dir=tmp_path / "outbox", explain_enabled=False)
    with TestClient(create_app(settings, sf, poll_interval=None)) as c:
        assert c.app.state.followup is None  # injected session factory (tests): off by default
    with TestClient(create_app(settings, sf, poll_interval=None, followup=True)) as c:
        fu = c.app.state.followup
        assert fu is not None and fu.explainer is None and fu.notifier is not None
        assert fu._thread is not None and fu._thread.is_alive()
    assert fu._thread is None


def test_followup_restarts_when_the_database_is_recreated(sf, tmp_path):
    fu = build(sf, tmp_path, explainer=False)
    with sf() as s:
        new_proposal(s)
        new_proposal(s, symbol="MSFT")
    fu.prime()
    assert fu.last_audit_id == 2
    Base.metadata.drop_all(sf.kw["bind"])  # what `daytrader replay` does without --keep
    Base.metadata.create_all(sf.kw["bind"])
    fu.tick()
    assert fu.last_audit_id == 0
    with sf() as s:
        new_proposal(s)  # id 1 again
    assert fu.tick() == 1
