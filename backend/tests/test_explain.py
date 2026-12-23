import threading

import pytest

from daytrader import proposals as P
from daytrader.api import events
from daytrader.explain import ExplainWorker, build_prompt, check, explain, explain_and_store, from_proposal
from daytrader.explain import template
from daytrader.explain.service import tidy

from .alerts_helpers import GOOD, client, new_proposal, ollama_down, ollama_ok


@pytest.fixture(autouse=True)
def db():
    engine = P.init_db("sqlite://")
    events.bus.reset()
    yield engine
    engine.dispose()


def pdict(**kw):
    return P.get(new_proposal(**kw)).to_dict()


# ---------------------------------------------------------------- facts + template


def test_facts_restate_the_trail():
    f = from_proposal(pdict())
    t = f.text()
    assert f.shares == 250 and f.max_loss == 250.0 and f.risk_per_share == 1.0
    for s in ("Entry: 100.00", "Stop: 99.00", "Target: 102.00", "Max loss if the stop is hit: $250.00",
              "Strategy checks: 2 of 2 passed", "expected net R 0.231", "threshold 0.2",
              "probability target first 45.2%", "Signal bar: 2026-12-01 10:25 ET"):  # fmt: skip
        assert s in t, s
    # top 3 SHAP contributions by size, with direction
    assert "Relative volume (value 2.5) pushed the score up" in t
    assert "RSI (value 61) pushed the score down" in t
    assert "Gap" not in t


def test_template_for_shadow_names_the_reason_and_risks():
    p = pdict(shadow="strategy_disabled: not enabled for live")
    txt = template.explain(from_proposal(p))
    assert "shadow signal" in txt and "strategy_disabled" in txt
    assert "Risks to watch:" in txt and "RSI against this setup" in txt
    # the template only uses trail numbers, so it passes its own check
    assert check(txt, from_proposal(p).text()).ok


def test_template_without_model():
    txt = template.explain(from_proposal(pdict(ml=None)))
    assert "No model score" in txt and "max loss $250.00" in txt


# ---------------------------------------------------------------- validation


FACTS = "Entry: 101.2345\nShares: 250\nMax loss: $1,250.00\nprobability 45.2%\nbar 10:25 ET"


def test_check_accepts_trail_numbers_and_roundings():
    v = check("Entry near 101.23 (101), 250 shares, max loss $1,250, about 45% at 10:25 ET, ema20 above.", FACTS)
    assert v.ok, v.problems


def test_check_rejects_invented_numbers():
    v = check("Entry 101.23 with 250 shares; price could run to 110 by noon, a 3x move.", FACTS)
    assert not v.ok
    assert v.unsupported == ["110", "3"]


def test_check_rejects_predictions_and_ignores_list_markers():
    assert not check("Entry 101.23 with 250 shares. The stock will reach its target today for sure.", FACTS).ok
    assert check("1. Entry 101.23 with 250 shares.\n2. Max loss $1,250.00 if the stop is hit.", FACTS).ok


def test_check_rejects_shadow_talk_for_a_tradable_proposal():
    txt = "Entry 101.23 with 250 shares. It was recorded for research only."
    assert check(txt, FACTS).ok
    assert check(txt, FACTS, shadow=True).ok
    v = check(txt, FACTS, shadow=False)
    assert not v.ok and "shadow" in v.problems[0]


def test_prompt_only_asks_about_what_exists():
    live = from_proposal(pdict(ml=None))
    _, user = build_prompt(live)
    assert "research" not in user.split("FACTS:")[1].split("Write two parts")[1]
    assert "what the model said" not in user
    _, user = build_prompt(from_proposal(pdict(shadow="strategy_disabled: x")))
    assert "shadow signal for research only" in user and "what the model said" in user


def test_tidy_puts_risks_on_their_own_lines():
    out = tidy("Para one.\n**Risks to watch:** - first risk - second risk")
    assert out == "Para one.\n\nRisks to watch:\n- first risk\n- second risk"


# ---------------------------------------------------------------- ollama


def test_llm_explanation_is_used_when_grounded():
    calls = []
    e = explain(pdict(), client(ollama_ok(GOOD, calls)))
    assert e.source == "llm" and e.attempts == 1 and e.fallback_reason is None
    assert e.text.endswith("- max loss if the stop is hit is $250.00")
    body = calls[0]
    assert body["stream"] is False and body["model"] == "qwen2.5:7b"
    assert "Max loss if the stop is hit: $250.00" in body["messages"][1]["content"]


def test_invented_number_retries_then_falls_back_to_template():
    bad = GOOD.replace("0.231", "0.9")  # not in the trail
    calls = []
    e = explain(pdict(), client(ollama_ok([bad, bad], calls)))
    assert e.source == "template" and e.attempts == 2
    assert e.unsupported_numbers == ["0.9"]
    assert "numbers not in the trail: 0.9" in e.fallback_reason
    assert "previous answer was rejected" in calls[1]["messages"][1]["content"]
    assert e.text.startswith("AAPL long (orb) at 10:25 ET")


def test_retry_can_recover():
    bad = GOOD.replace("0.231", "0.9")
    e = explain(pdict(), client(ollama_ok([bad, GOOD])))
    assert e.source == "llm" and e.attempts == 2


def test_ollama_down_uses_template_and_never_raises(monkeypatch):
    monkeypatch.setattr("daytrader.explain.service.time.sleep", lambda s: None)
    e = explain(pdict(), client(ollama_down()))
    assert e.source == "template"
    assert "ConnectError" in e.fallback_reason
    assert "Risks to watch:" in e.text


def test_explain_and_store_writes_rationale_meta_and_publishes():
    pid = new_proposal()
    published = []
    orig = events.bus.publish
    events.bus.publish = lambda ev: published.append(ev) or True
    try:
        e = explain_and_store(pid, client(ollama_ok(GOOD)))
    finally:
        events.bus.publish = orig
    p = P.get(pid)
    assert p.rationale == e.text
    assert p.trail["explanation"]["source"] == "llm" and p.trail["explanation"]["model"] == "qwen2.5:7b"
    assert p.status == "PROPOSED" and len(p.events) == 1  # not a state change
    assert published and published[0]["proposal"]["has_rationale"] is True
    # already explained: skipped unless forced
    assert explain_and_store(pid, client(ollama_down())) is None
    e2 = explain_and_store(pid, None, force=True)
    assert e2.source == "template" and P.get(pid).trail["explanation"]["fallback_reason"] == "llm disabled"


# ---------------------------------------------------------------- worker


def test_worker_runs_off_thread_urgent_first_and_calls_back():
    shadow_id = new_proposal(symbol="MSFT", shadow="strategy_disabled: x")
    live_id = new_proposal(symbol="NVDA")
    order, done = [], threading.Event()
    w = ExplainWorker(client(ollama_ok(GOOD)), publish=False)
    assert w.submit(shadow_id, lambda pid, e: order.append((pid, e.source)))
    assert not w.submit(shadow_id)  # already queued
    w.submit(live_id, lambda pid, e: (order.append((pid, e.source)), done.set()), urgent=True)
    w.start()
    try:
        w.drain(10)
    finally:
        w.stop()
    assert [pid for pid, _ in order] == [live_id, shadow_id]
    assert P.get(shadow_id).rationale and P.get(live_id).rationale


def test_worker_survives_a_missing_proposal():
    got = []
    w = ExplainWorker(None, publish=False).start()
    try:
        w.submit(9999, lambda pid, e: got.append((pid, e)))
        w.drain(10)
    finally:
        w.stop()
    assert got == [(9999, None)]
