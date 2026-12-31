import pandas as pd
import pytest
from typer.testing import CliRunner

from daytrader.data import news_live as L

T0 = pd.Timestamp("2026-12-29 15:00", tz="UTC")
MIN = pd.Timedelta(minutes=1)


def art(i, at, headline="A", updated=None, symbols=("AAPL",)):
    return {"id": i, "created_at": at.isoformat(), "updated_at": (updated or at).isoformat(), "headline": headline, "symbols": list(symbols), "source": "x",
            "summary": "never stored", "content": "never stored"}


class World:
    """A clock that moves when the collector sleeps, and an API that shows what exists by then."""

    def __init__(self, articles=(), down=()):
        self.now, self.articles, self.down, self.asked = T0, articles, down, []

    def clock(self):
        return self.now

    def sleep(self, s):
        self.now += pd.Timedelta(seconds=s)

    def get(self, p):
        self.asked.append(p)
        if any(a <= self.now < b for a, b in self.down):
            raise ConnectionError("offline")
        start = pd.Timestamp(p["start"])
        shown = {}
        for a in self.articles:
            if start <= pd.Timestamp(a["updated_at"]) <= self.now:
                shown[a["id"]] = a  # the API only ever shows the newest version
        return {"news": list(shown.values())}

    def run(self, store, checks):
        L.collect(store, self.get, checks=checks, clock=self.clock, sleep=self.sleep)


@pytest.fixture
def store(tmp_path):
    s = L.NewsStore(tmp_path / "n.db")
    yield s
    s.close()


def rows(store):
    return pd.read_sql("SELECT * FROM versions ORDER BY id, version", store.db)


def test_repeats_are_saved_once_and_first_seen_is_our_time(store):
    World([art(1, T0 + pd.Timedelta(seconds=30))]).run(store, 5)
    d = rows(store)
    assert len(d) == 1 and d.at[0, "first_seen"] == L._text(T0 + MIN) and d.at[0, "backfill"] == 0


def test_edits_add_a_version_and_replay_shows_only_what_was_known(store):
    World([art(1, T0, "first"), art(1, T0, "second", updated=T0 + 3 * MIN)]).run(store, 6)
    assert list(rows(store)["headline"]) == ["first", "second"]
    assert list(store._known_at(T0 + 2 * MIN)["headline"]) == ["first"]
    assert list(store._known_at(T0 + 4 * MIN)["headline"]) == ["second"]
    assert store._known_at(T0).empty  # seen exactly at T0 is not known at T0


def test_late_arrivals_are_hidden_from_a_replay(store):
    late = art(2, T0 - 60 * MIN) | {"updated_at": (T0 + 5 * MIN).isoformat()}
    World([late]).run(store, 8)
    assert store._known_at(T0 + 4 * MIN).empty and len(store._known_at(T0 + 6 * MIN)) == 1


def test_older_copies_do_not_undo_an_edit(store):
    store.add([art(1, T0, "new", updated=T0 + MIN)], T0 + 2 * MIN, T0)
    assert store.add([art(1, T0, "old")], T0 + 3 * MIN, T0) == 0


def test_outage_is_missing_data_not_quiet_time(store):
    w = World([art(1, T0 + 4 * MIN)], down=[(T0 + 3 * MIN, T0 + 20 * MIN)])
    w.run(store, 25)
    assert store.covered(T0, T0 + 2 * MIN) and store.covered(T0 + 20 * MIN, T0 + 24 * MIN)
    assert not store.covered(T0 + 2 * MIN, T0 + 5 * MIN) and not store.covered(T0, T0 + 24 * MIN)
    d = rows(store)
    assert d.at[0, "first_seen"] == L._text(T0 + 20 * MIN) and d.at[0, "backfill"] == 1
    assert [r[3] for r in store.status()["runs"]] == ["stopped", "check failed: ConnectionError"]


def test_a_sleeping_computer_ends_the_stretch(store):
    w = World()
    naps = iter([60, 3600, 60, 60])
    L.collect(store, w.get, checks=4, clock=w.clock, sleep=lambda _: w.sleep(next(naps)))
    assert len(store.status()["runs"]) == 2 and not store.covered(T0, T0 + 62 * MIN)


def test_restart_looks_back_to_the_last_check_but_not_forever(store):
    World().run(store, 1)
    w = World()
    w.now = T0 + pd.Timedelta(hours=10)
    w.run(store, 1)
    assert pd.Timestamp(w.asked[0]["start"]) == T0 - L.OVERLAP
    w.now = T0 + pd.Timedelta(days=30)
    w.asked.clear()
    w.run(store, 1)
    assert pd.Timestamp(w.asked[0]["start"]) == w.now - L.MAX_BACKFILL


def test_pages_are_followed_and_a_broken_page_saves_nothing(store):
    calls = []

    def get(p):
        calls.append(p)
        if "page_token" in p:
            raise TimeoutError
        return {"news": [art(1, T0)], "next_page_token": "x"}

    L.collect(store, get, checks=1, clock=lambda: T0, sleep=lambda s: None)
    assert len(calls) == 2 and rows(store).empty and store.last_ok() is None


def test_article_text_is_never_stored(store):
    World([art(1, T0)]).run(store, 1)
    assert "never stored" not in rows(store).to_string()


def test_reading_for_research_is_locked(store):
    for design in (None, "anything"):
        with pytest.raises(L.LockedPeriodError):
            store.known_at(T0, design)


def test_research_and_model_code_do_not_import_the_collector():
    from daytrader.config import BACKEND

    for d in ("research", "ml", "engine", "strategies"):
        for f in (BACKEND / "daytrader" / d).rglob("*.py"):
            assert "news_live" not in f.read_text(encoding="utf-8"), f


def test_status_command(tmp_path):
    from daytrader.cli import app

    r = CliRunner().invoke(app, ["news-collect", "--status", "--db", str(tmp_path / "n.db")])
    assert r.exit_code == 0 and "0 articles" in r.output and "never" in r.output
