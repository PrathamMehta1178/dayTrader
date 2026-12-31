"""Fixes for the first CodeQL scan."""

from fastapi.testclient import TestClient

from daytrader.api.app import create_app
from daytrader.api.auth import Auth
from daytrader.config import Settings


def test_session_survives_a_restart_only_with_the_same_secret_and_password():
    token = Auth("pw", "secret").issue()
    assert Auth("pw", "secret").verify(token)
    assert not Auth("other", "secret").verify(token)
    assert not Auth("pw", "other").verify(token)
    assert not Auth("pw").verify(token)


def test_password_check():
    a = Auth("pw")
    assert a.check_password("pw") and not a.check_password("PW") and not a.check_password("")
    assert not Auth("").check_password("")


def test_health_hides_database_error_details():
    def broken():
        raise RuntimeError("C:/private/path.db is locked")

    app = create_app(settings=Settings(_env_file=None), session_factory=broken)
    r = TestClient(app, client=("127.0.0.1", 5000)).get("/api/health")
    assert r.json()["status"] == "degraded" and r.json()["db"] == "error"
    assert "private" not in r.text
