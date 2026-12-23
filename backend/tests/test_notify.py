from datetime import date, datetime, time, timezone
from email import message_from_bytes, policy

import pytest

from daytrader import proposals as P
from daytrader.config import Settings
from daytrader.notify import Mailer, Notifier, eod_summary
from daytrader.notify.emails import event_email, proposal_email
from daytrader.notify.store import NotificationLog

from .alerts_helpers import T0, new_proposal


@pytest.fixture(autouse=True)
def db():
    engine = P.init_db("sqlite://")
    yield engine
    engine.dispose()


class FakeSMTP:
    """Records the conversation; never opens a socket."""

    instances: list["FakeSMTP"] = []
    fail = False

    def __init__(self, host, port, timeout=None):
        self.host, self.port, self.calls, self.sent = host, port, [], []
        FakeSMTP.instances.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def ehlo(self):
        self.calls.append("ehlo")

    def starttls(self, context=None):
        self.calls.append("starttls")

    def login(self, user, password):
        if FakeSMTP.fail:
            raise OSError("535 bad credentials")
        self.calls.append(("login", user, password))

    def send_message(self, msg):
        self.sent.append(msg)


@pytest.fixture(autouse=True)
def reset_smtp():
    FakeSMTP.instances, FakeSMTP.fail = [], False


def outbox_mailer(tmp_path):
    return Mailer(outbox=tmp_path / "outbox", smtp_factory=FakeSMTP)


def smtp_mailer(tmp_path):
    return Mailer(user="me@gmail.com", password="abcd efgh ijkl mnop", outbox=tmp_path / "outbox", smtp_factory=FakeSMTP)


class Clock:
    def __init__(self, t=0.0):
        self.t = t

    def __call__(self):
        return self.t


def notifier(mailer, **kw):
    kw.setdefault("eod_time", None)
    return Notifier(mailer, dashboard_url="http://dash.test", **kw)


def msg_of(path):
    return message_from_bytes(path.read_bytes(), policy=policy.default)


def outbox_files(tmp_path, suffix=".eml"):
    d = tmp_path / "outbox"
    return sorted(d.glob(f"*{suffix}")) if d.exists() else []


# ---------------------------------------------------------------- mailer


def test_without_credentials_emails_go_to_the_outbox(tmp_path):
    m = Mailer.from_settings(Settings(_env_file=None, outbox_dir=tmp_path / "outbox"), smtp_factory=FakeSMTP)
    assert not m.enabled and m.transport.startswith("outbox")
    p = P.get(new_proposal()).to_dict()
    where = m.send(proposal_email(p, "http://dash.test"))
    assert where.endswith(".eml") and not FakeSMTP.instances
    [eml] = outbox_files(tmp_path)
    msg = msg_of(eml)
    assert msg["Subject"].startswith("[dayTrader] NEW proposal: BUY 250 AAPL @ 100.00 (orb)")
    text = msg.get_body(("plain",)).get_content()
    assert "Max loss if stopped: $250.00" in text and "http://dash.test/proposals/1" in text
    assert "Explanation (template):" in text  # no LLM rationale yet: template
    assert outbox_files(tmp_path, ".html")


def test_smtp_uses_starttls_and_the_app_password(tmp_path):
    m = smtp_mailer(tmp_path)
    assert m.enabled and m.to == "me@gmail.com"
    p = P.get(new_proposal()).to_dict()
    assert m.send(proposal_email(p, "http://dash.test")) == "smtp"
    [s] = FakeSMTP.instances
    assert (s.host, s.port) == ("smtp.gmail.com", 587)
    assert s.calls[:2] == ["ehlo", "starttls"]
    assert ("login", "me@gmail.com", "abcdefghijklmnop") in s.calls  # spaces stripped
    msg = s.sent[0]
    assert msg["To"] == "me@gmail.com" and msg.get_body(("html",)) is not None
    assert not outbox_files(tmp_path)


# ---------------------------------------------------------------- notifier


def test_new_proposal_email_once(tmp_path):
    n = notifier(outbox_mailer(tmp_path))
    pid = new_proposal()
    P.set_rationale(pid, "LLM text for AAPL.")
    with P.session_scope() as s:
        p = P.get(pid, session=s)
        p.trail = {**p.trail, "explanation": {"source": "llm"}}
    assert n.on_created(pid) == "outbox"
    assert n.on_created(pid) == "duplicate"
    [eml] = outbox_files(tmp_path)
    assert "Explanation (LLM):\nLLM text for AAPL." in msg_of(eml).get_body(("plain",)).get_content()
    with P.session_scope() as s:
        [row] = s.query(NotificationLog).all()
        assert row.key.startswith(f"proposal:{pid}:PROPOSED:2026-12-01T15:25")
        assert (row.kind, row.transport, row.proposal_id) == ("proposal", "outbox", pid)


def test_shadow_signals_are_not_emailed_by_default(tmp_path):
    pid = new_proposal(shadow="strategy_disabled: shadow mode")
    assert notifier(outbox_mailer(tmp_path)).on_created(pid) is None
    assert notifier(outbox_mailer(tmp_path), shadow=True).on_created(pid) == "outbox"
    [eml] = outbox_files(tmp_path)
    assert "SHADOW signal" in msg_of(eml)["Subject"]


def test_no_new_proposal_email_once_it_is_decided(tmp_path):
    pid = new_proposal()
    P.approve(pid, "me", now=T0)
    assert notifier(outbox_mailer(tmp_path)).on_created(pid) is None


def test_trade_event_emails(tmp_path):
    n = notifier(outbox_mailer(tmp_path))
    pid = new_proposal()
    P.approve(pid, "me", now=T0)
    P.mark_submitted(pid, "o-1", now=T0)
    P.mark_filled(pid, 100.05, 250, filled_at=T0)
    P.close(pid, 102.0, "target", closed_at=T0)
    evs = {e.to_status: e.to_dict() for e in P.get(pid).events}
    assert n.on_transition(pid, evs["APPROVED"]) is None  # not in NOTIFY_EVENTS by default
    assert n.on_transition(pid, evs["SUBMITTED"]) is None
    assert n.on_transition(pid, evs["FILLED"]) == "outbox"
    assert n.on_transition(pid, evs["CLOSED"]) == "outbox"
    assert n.on_transition(pid, evs["CLOSED"]) == "duplicate"
    subjects = [msg_of(f)["Subject"] for f in outbox_files(tmp_path)]
    assert subjects == ["[dayTrader] Filled: BUY 250 AAPL @ 100.05", "[dayTrader] Closed (target): AAPL +$487.50"]


def test_cancelled_and_expired_emails(tmp_path):
    n = notifier(outbox_mailer(tmp_path))
    a, b, c = new_proposal(symbol="AAPL"), new_proposal(symbol="MSFT"), new_proposal(symbol="NVDA")
    assert n.on_created(b) == "outbox"
    P.expire(c, "ttl elapsed", now=T0)  # never announced: no expiry email either
    assert n.on_transition(c, P.get(c).events[-1].to_dict()) is None
    P.approve(a, "me", now=T0)
    P.cancel(a, "executor", "price moved 0.6R away")
    P.expire(b, "ttl elapsed", now=T0)
    for pid in (a, b):
        n.on_transition(pid, P.get(pid).events[-1].to_dict())
    subjects = [msg_of(f)["Subject"] for f in outbox_files(tmp_path)][1:]
    assert subjects == [f"[dayTrader] Cancelled: AAPL #{a} (price moved 0.6R away)", f"[dayTrader] Expired: MSFT #{b} (ttl elapsed)"]


def test_rate_limit_folds_overflow_into_one_digest(tmp_path):
    mono = Clock()
    n = notifier(outbox_mailer(tmp_path), rate_limit=2, rate_window_s=600, monotonic=mono)
    ids = [new_proposal(symbol=s) for s in ("AAPL", "MSFT", "NVDA", "AMD")]
    assert [n.on_created(i) for i in ids] == ["outbox", "outbox", "batched", "batched"]
    assert n.on_created(ids[3]) == "duplicate"  # already waiting in the batch
    assert n.flush() is None  # no room yet
    mono.t = 601
    assert n.flush() == "outbox"
    files = outbox_files(tmp_path)
    assert len(files) == 3
    digest = msg_of(files[-1])
    assert digest["Subject"].startswith("[dayTrader] 2 more alerts: NEW proposal: BUY 250 NVDA")
    assert n.on_created(ids[2]) == "duplicate"  # batched ones count as sent


def test_smtp_failure_keeps_a_copy_and_does_not_raise(tmp_path):
    FakeSMTP.fail = True
    n = notifier(smtp_mailer(tmp_path))
    pid = new_proposal()
    assert n.on_created(pid) == "failed"
    [eml] = outbox_files(tmp_path)
    assert "-FAILED-" in eml.name
    with P.session_scope() as s:
        assert s.query(NotificationLog).one().transport == "failed"


def test_send_test_is_never_deduplicated(tmp_path):
    n = notifier(outbox_mailer(tmp_path))
    assert n.send_test() == "outbox" and n.send_test() == "outbox"


# ---------------------------------------------------------------- end of day


def _trading_day():
    a = new_proposal(symbol="AAPL")
    P.approve(a, "me", now=T0)
    P.mark_submitted(a, "o-1", now=T0)
    P.mark_filled(a, 100.0, 250, filled_at=T0)
    P.close(a, 99.0, "stop", closed_at=T0)
    b = new_proposal(symbol="MSFT")
    P.reject(b, "me", "too late in the move", now=T0)
    new_proposal(symbol="NVDA", shadow="strategy_disabled: shadow mode")
    new_proposal(symbol="AMD", shadow="model_below_threshold: m1")
    new_proposal(symbol="TSLA", shadow="strategy_disabled: shadow mode")
    return a, b


def test_eod_summary_counts():
    a, _ = _trading_day()
    with P.session_scope() as s:
        summ = eod_summary(date(2026, 12, 1), s)
    assert (summ["proposed"], summ["approved"], summ["rejected"], summ["filled"], summ["closed"]) == (2, 1, 1, 1, 1)
    assert summ["shadow"] == 3 and summ["shadow_reasons"] == {"strategy_disabled": 2, "model_below_threshold": 1}
    assert summ["realized_pnl"] == -250.0
    assert [t["id"] for t in summ["trades"]][0] == a and summ["trades"][0]["exit_reason"] == "stop"
    with P.session_scope() as s:
        assert eod_summary(date(2026, 12, 2), s)["activity"] == 0


def test_eod_is_sent_once_after_the_close(tmp_path):
    _trading_day()
    n = notifier(outbox_mailer(tmp_path), eod_time=time(16, 10))
    n.tick(datetime(2026, 12, 1, 20, 0, tzinfo=timezone.utc))  # 15:00 ET: too early
    assert not outbox_files(tmp_path)
    n.tick(datetime(2026, 12, 1, 21, 15, tzinfo=timezone.utc))  # 16:15 ET
    n.tick(datetime(2026, 12, 1, 21, 16, tzinfo=timezone.utc))
    [eml] = outbox_files(tmp_path)
    msg = msg_of(eml)
    assert msg["Subject"] == "[dayTrader] End of day 2026-12-01: 2 proposed, 1 approved, 1 filled, P&L -$250.00"
    assert "strategy_disabled: 2" in msg.get_body(("plain",)).get_content()


def test_eod_skips_days_without_activity(tmp_path):
    n = notifier(outbox_mailer(tmp_path), eod_time=time(16, 10))
    n.tick(datetime(2026, 12, 2, 21, 15, tzinfo=timezone.utc))
    n.tick(datetime(2026, 12, 2, 21, 16, tzinfo=timezone.utc))
    assert not outbox_files(tmp_path)
    with P.session_scope() as s:
        assert s.query(NotificationLog).one().transport == "skipped"


def test_event_email_without_fill_details_does_not_crash():
    p = P.get(new_proposal()).to_dict()
    e = event_email(p, {"id": 7, "to_status": "CLOSED", "note": None, "at": T0.isoformat(), "actor": "broker"}, "http://d")
    assert "P&L" in e.text and e.key == f"event:{p['id']}:CLOSED:{T0.isoformat()}"


def test_audit_notes_without_a_state_change_send_no_email(tmp_path):
    """Reconciliation / flatten notes keep the status (FILLED -> FILLED): not a new fill."""
    n = notifier(outbox_mailer(tmp_path))
    pid = new_proposal()
    P.approve(pid, "me", now=T0)
    P.mark_submitted(pid, "o-1", now=T0)
    P.mark_filled(pid, 100.05, 250, filled_at=T0)
    P.record_check(pid, "reconcile", {"code": "x"}, note="reconcile warning: x", now=T0)
    note = P.get(pid).events[-1].to_dict()
    assert note["from_status"] == note["to_status"] == "FILLED"
    assert n.on_transition(pid, note) is None and outbox_files(tmp_path) == []


def test_ops_alert_is_sent_once_per_key(tmp_path):
    n = notifier(outbox_mailer(tmp_path))
    assert n.alert("eod:2026-12-22:not_flat", "1 trade still open", ["#1 AAPL FILLED"]) == "outbox"
    assert n.alert("eod:2026-12-22:not_flat", "1 trade still open", ["#1 AAPL FILLED"]) == "duplicate"
    [eml] = outbox_files(tmp_path)
    msg = msg_of(eml)
    assert msg["Subject"] == "[dayTrader] ALERT: 1 trade still open"
    assert "#1 AAPL FILLED" in msg.get_body(("plain",)).get_content() and "http://dash.test/broker" in msg.get_body(("plain",)).get_content()
