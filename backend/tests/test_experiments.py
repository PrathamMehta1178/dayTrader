"""Cached experiment data must match the settings and file it is reported under."""

from dataclasses import fields, replace
from datetime import date

import pandas as pd
import pytest

from daytrader.costs import CostModel
from daytrader.research import experiments as E
from daytrader.strategies.orb import OpeningRangeBreakout, ORBParams


@pytest.fixture
def exp(tmp_path, monkeypatch):
    monkeypatch.setattr(E, "DATASET_DIR", tmp_path)
    monkeypatch.setattr(E, "_git_sha", lambda: "abc1234")
    calls = []

    def build(e, workers, progress):
        calls.append(e.name)
        return pd.DataFrame({"x": [1.0, 2.0]})

    return E.Experiment("t", "test", builder=build, start=date(2024, 1, 2), end=date(2024, 2, 1)), calls


def test_cache_is_reused_only_for_the_same_settings(exp):
    e, calls = exp
    E.load_or_build(e)
    E.load_or_build(e)
    assert calls == ["t"] and E.built_at_revision("t") == "abc1234"
    changed = replace(e, cost=CostModel(min_bps=5.0))
    with pytest.raises(ValueError, match="settings changed"):
        E.load_or_build(changed)
    E.load_or_build(changed, rebuild=True)
    E.load_or_build(changed)
    assert calls == ["t", "t"]


def test_edited_cache_file_is_refused(exp):
    e, _ = exp
    E.load_or_build(e)
    pd.DataFrame({"x": [9.0]}).to_parquet(E.dataset_path("t"))
    with pytest.raises(ValueError, match="file changed"):
        E.load_or_build(e)


def test_cache_from_before_build_records_still_loads(exp, caplog):
    e, calls = exp
    E.load_or_build(e)
    E.meta_path("t").unlink()
    E.load_or_build(e)
    assert calls == ["t"] and "no build record" in caplog.text


def test_fingerprint_sees_strategy_parameters_and_is_stable():
    def fp(**kw):
        make = lambda: [OpeningRangeBreakout(ORBParams(**kw))]  # noqa: E731
        return E.fingerprint(E.Experiment("t", "", strategies=make), ["SPY"])

    name = next(f.name for f in fields(ORBParams) if isinstance(f.default, float))
    assert fp() == fp()
    assert fp() != fp(**{name: getattr(ORBParams(), name) + 1})


def test_every_registered_experiment_has_a_stable_fingerprint():
    for e in E.REGISTRY.values():
        assert E.fingerprint(e, ["SPY"]) == E.fingerprint(e, ["SPY"]), e.name
