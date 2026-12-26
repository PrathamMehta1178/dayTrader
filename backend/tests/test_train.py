import json

import numpy as np
import pandas as pd
import pytest

from daytrader.ml import model as model_mod
from daytrader.ml.calibration import reliability
from daytrader.ml.dataset import feature_matrix
from daytrader.ml.features import FEATURES
from daytrader.ml.model import Scorer, save_model
from daytrader.ml.train import pick_threshold, walk_forward


def synthetic_dataset(n_days=80, per_day=12, seed=0):
    """rel_volume carries real signal; everything else is noise."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2026-01-05", periods=n_days)
    rows = []
    for d in days:
        for k in range(per_day):
            ts = pd.Timestamp(d.date().isoformat() + " 10:00", tz="America/New_York") + pd.Timedelta(minutes=k)
            feats = {f: rng.normal() for f in FEATURES}
            feats["rel_volume"] = rng.uniform(0.5, 4.0)
            feats["reward_risk"] = 2.0
            p_hit = 0.15 + 0.6 * (feats["rel_volume"] > 2.5)
            hit = int(rng.random() < p_hit)
            rows.append({
                "symbol": "T", "strategy": "orb", "side": "long", "timestamp": ts,
                **{f"x_{f}": v for f, v in feats.items()},
                "outcome": "target" if hit else "stop", "r_multiple": 2.0 if hit else -1.0, "hit_target": hit,
            })
    return pd.DataFrame(rows)


def test_walk_forward_finds_signal_and_keeps_test_separate():
    ds = synthetic_dataset()
    report, final = walk_forward(ds)
    assert report.test_auc > 0.7 and report.oos_auc > 0.7
    assert report.test_selected["avg_r"] > report.test_all["avg_r"]
    assert report.dev_days[1] < report.test_days[0]
    assert len(report.test_predictions) == report.test_all["n"]


def test_pick_threshold_respects_min_n():
    er = np.array([0.9, 0.1, 0.1, 0.1])
    realized = np.array([5.0, 0.0, 0.0, 0.0])
    t, _ = pick_threshold(er, realized, min_n=2)
    assert t <= 0.1  # 0.9 alone has the best average but too few trades


def test_scorer_round_trip_and_shap_sums(tmp_path, monkeypatch):
    monkeypatch.setattr(model_mod, "MODEL_DIR", tmp_path)
    ds = synthetic_dataset(n_days=40)
    report, final = walk_forward(ds)
    save_model(final, report.to_dict(), "synthetic", version="v1")
    scorer = Scorer.load()
    assert scorer.version == "v1"

    feats = {f: 0.0 for f in FEATURES} | {"rel_volume": 3.5, "reward_risk": 2.0}
    res = scorer.score_features(feats, top_n=len(FEATURES))
    X = feature_matrix(pd.DataFrame([{f"x_{k}": v for k, v in feats.items()}]))
    assert res.probability == pytest.approx(final.predict_proba(X)[0, 1], abs=1e-3)
    assert res.contributions[0].feature == "rel_volume"
    logit = sum(c.contribution for c in res.contributions) + res.base_value
    assert 1 / (1 + np.exp(-logit)) == pytest.approx(res.probability, abs=1e-3)
    d = res.to_dict()
    assert d["score"] == res.expected_r and d["model_version"] == "v1"


def test_training_never_sees_the_locked_holdout():
    ds = synthetic_dataset(n_days=60)
    late = ds.copy()
    late["timestamp"] += pd.Timedelta(days=280)  # 2026-10-12 onward
    late["hit_target"] = 1 - late["hit_target"]  # would change the model if it were read
    report, final = walk_forward(ds)
    report2, final2 = walk_forward(pd.concat([ds, late], ignore_index=True))
    assert report2.test_days == report.test_days and report2.n_rows == report.n_rows
    assert final2.booster_.model_to_string() == final.booster_.model_to_string()
    with pytest.raises(ValueError, match="locked holdout"):
        walk_forward(late)


def test_saved_model_records_its_origin_and_detects_tampering(tmp_path, monkeypatch):
    monkeypatch.setattr(model_mod, "MODEL_DIR", tmp_path)
    report, final = walk_forward(synthetic_dataset(n_days=40))
    d = save_model(final, report.to_dict(), "synthetic", version="v1")
    origin = json.loads((d / "meta.json").read_text())["provenance"]
    assert origin["params"]["random_state"] == 7 and origin["versions"]["lightgbm"]
    assert Scorer.load().sha256 == origin["model_sha256"]["model.txt"]
    (d / "model.txt").write_text((d / "model.txt").read_text() + "\n")
    with pytest.raises(ValueError, match="does not match"):
        Scorer.load()


def test_stored_score_can_be_recomputed_from_its_own_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(model_mod, "MODEL_DIR", tmp_path)
    report, final = walk_forward(synthetic_dataset(n_days=40))
    save_model(final, report.to_dict(), "synthetic", version="v1")
    scorer = Scorer.load()
    feats = {f: 0.123456789 * i for i, f in enumerate(FEATURES)} | {"rsi": float("nan")}
    first = json.loads(json.dumps(scorer.score_features(feats).to_dict()))
    assert set(first["inputs"]) == set(FEATURES) and first["inputs"]["rsi"] is None
    again = scorer.score_features({k: np.nan if v is None else v for k, v in first["inputs"].items()}).to_dict()
    assert json.loads(json.dumps(again)) == first
    assert first["score_label"] == "expected R before costs"


def test_reliability():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.05, 0.95, 20_000)
    y = rng.random(len(p)) < p
    good, bad = reliability(p, y), reliability(np.clip(p + 0.3, 0, 1), y)
    assert good["calibration_error"] < 0.02 and good["skill"] > 0.2
    assert bad["calibration_error"] > 0.2 and bad["skill"] < good["skill"]
    assert reliability(np.array([np.nan]), np.array([1.0])) is None
