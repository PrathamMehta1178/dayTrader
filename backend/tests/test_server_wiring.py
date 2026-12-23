"""`daytrader serve` builds its app through execution.server; explanations and email alerts
must be switched on there too (create_app only defaults them on without an injected
session factory)."""

from types import SimpleNamespace

import pytest

from daytrader.execution import server


@pytest.mark.parametrize(("explain", "notify", "expected"), [(True, False, True), (False, True, True), (False, False, False)])
def test_server_app_turns_on_followup(monkeypatch, explain, notify, expected):
    settings = SimpleNamespace(
        explain_enabled=explain, notify_enabled=notify, execution_enabled=False, execution_sync_seconds=5
    )
    seen = {}

    class Stub:
        def __init__(self, *a, **k):
            pass

        @classmethod
        def from_settings(cls, *a, **k):
            return cls()

        def tick(self):
            return []

    monkeypatch.setattr(server, "get_settings", lambda: settings)
    monkeypatch.setattr(server, "_default_session_factory", lambda s: object())
    monkeypatch.setattr(server, "AlpacaMarketStatus", Stub)
    monkeypatch.setattr(server, "Revalidator", Stub)
    monkeypatch.setattr(server, "HaltWatcher", Stub)
    app = SimpleNamespace(state=SimpleNamespace())
    monkeypatch.setattr(server, "create_app", lambda *a, **k: seen.update(k) or app)

    assert server.create_server_app() is app
    assert seen["followup"] is expected
