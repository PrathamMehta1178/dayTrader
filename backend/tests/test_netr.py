import numpy as np
import pandas as pd
import pytest

from daytrader.ml import model as model_mod
from daytrader.ml import netr
from daytrader.ml.features import FEATURES
from daytrader.ml.model import Scorer, save_model


def net_dataset(start="2026-01-05", n_days=180, per_day=14, seed=0):
    """rel_volume > 2.5 has a positive net edge; big-RR setups look great on gross labels but lose net."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(start, periods=n_days)
    rows = []
    for d in days:
        for k in range(per_day):
            ts = pd.Timestamp(d.date().isoformat() + " 10:00", tz="America/New_York") + pd.Timedelta(minutes=k)
            f = {x: rng.normal() for x in FEATURES}
            f["rel_volume"] = rng.uniform(0.5, 4.0)
            f["reward_risk"] = rng.choice([1.5, 2.0, 6.0])
            good = f["rel_volume"] > 2.5
            big = f["reward_risk"] == 6.0
            # Big-RR setups "hit" often on gross (ideal) fills but realize little net (as in the
            # real data); normal setups have a net edge only when rel_volume is high.
            p = 0.3 if big else (0.6 if good else 0.25)
            hit = rng.random() < p
            gross = f["reward_risk"] if hit else -1.0
            net = (0.5 if big else gross) - 0.15 if hit else -1.15
            rows.append({
                "symbol": "T", "strategy": "vwap_reversion" if k % 2 else "orb", "side": "long", "timestamp": ts,
                **{f"x_{x}": v for x, v in f.items()},
                "r_multiple": gross, "hit_target": int(hit), "net_r": net,
            })
    return pd.DataFrame(rows)


def test_holdout_is_never_used():
    ds = net_dataset(start="2026-06-01", n_days=150)  # runs past 2026-10-01
    v = netr.Variant("t", target="net_reg", seeds=(0,))
    rep = netr.run(ds, v, n_folds=2)
    assert rep.test_days[1] < "2026-10-01"
    assert pd.to_datetime(rep.test_predictions["timestamp"]).max() < pd.Timestamp("2026-10-01", tz="America/New_York")


@pytest.mark.parametrize("target", ["net_cls", "net_reg", "net_cls_iso"])
def test_net_variants_find_signal(target):
    rep = netr.run(net_dataset(), netr.Variant(target, target=target, seeds=(0, 1)))
    assert rep.test["auc"] > 0.6
    assert rep.test["selected"]["avg"] > rep.test["all"]["avg"]
    assert rep.dev_days[1] < rep.test_days[0]
    assert rep.importance_stability["top"][0]["feature"] == "rel_volume"


def test_isotonic_score_is_expected_net_r():
    rep = netr.run(net_dataset(), netr.Variant("iso", target="net_cls_iso", seeds=(0,)))
    y = np.asarray(rep.iso["y"])
    assert (np.diff(y) >= 0).all()
    tp = rep.test_predictions
    # calibrated scores are in R units and roughly match realized net R by bucket
    hi = tp[tp["score"] > 0.3]
    lo = tp[tp["score"] < 0]
    assert hi["net_r"].mean() > 0.3 and lo["net_r"].mean() < 0


def test_gross_score_favours_big_rr_and_net_does_not():
    ds = net_dataset()
    g = netr.run(ds, netr.Variant("g", target="gross_cls", seeds=(0,)))
    n = netr.run(ds, netr.Variant("n", target="net_cls_iso", seeds=(0,)))
    assert n.test["selected"]["avg"] > g.test["selected"]["avg"]


def test_per_strategy_and_feature_subset():
    v = netr.Variant("ps", target="net_reg", per_strategy=True, seeds=(0,), features=netr.BASE_FEATURES)
    rep = netr.run(net_dataset(), v)
    assert set(rep.by_strategy) == {"orb", "vwap_reversion"}
    assert rep.n_features == len(netr.BASE_FEATURES) < len(FEATURES)


def test_missing_regime_columns_become_nan():
    ds = net_dataset(n_days=5).drop(columns=["x_adr_pct"])
    X = netr.matrix(ds, FEATURES)
    assert X["adr_pct"].isna().all() and list(X.columns) == FEATURES


def test_diff_ci_brackets_point():
    rng = np.random.default_rng(0)
    r = rng.normal(0, 1, 2000)
    days = np.repeat(np.arange(200), 10)
    sel = rng.random(2000) < 0.3
    r[sel] += 0.5
    d, lo, hi = netr.diff_ci(r, sel, days)
    assert lo < d < hi and lo > 0


@pytest.mark.parametrize("target", ["net_cls_iso", "net_reg"])
def test_scorer_round_trip_net(tmp_path, monkeypatch, target):
    monkeypatch.setattr(model_mod, "MODEL_DIR", tmp_path)
    ds = net_dataset(n_days=80)
    v = netr.Variant(target, target=target, seeds=(0,))
    rep = netr.run(ds, v)
    (final,) = netr.fit_final(ds, v)
    save_model([final], rep.to_dict(), "syn", version="v2", features=v.features, score_type=target, calibration=rep.iso)
    sc = Scorer.load()
    feats = {f: 0.0 for f in FEATURES} | {"rel_volume": 3.5, "reward_risk": 2.0}
    res = sc.score_features(feats)
    X = netr.matrix(pd.DataFrame([{f"x_{k}": v for k, v in feats.items()}]), v.features)
    if target == "net_reg":
        assert res.expected_r == pytest.approx(final.predict(X)[0], abs=1e-3)
        assert np.isnan(res.probability)
    else:
        p = final.predict_proba(X)[0, 1]
        assert res.expected_r == pytest.approx(np.interp(p, rep.iso["x"], rep.iso["y"]), abs=1e-3)
    d = res.to_dict()
    assert d["score"] == res.expected_r and d["model_version"] == "v2"
    assert res.passed == (res.expected_r >= rep.threshold)


def test_within_strategy_and_strategy_only_diagnostics():
    from daytrader.ml.compare import strategy_only, within_strategy

    rep = netr.run(net_dataset(), netr.Variant("w", target="net_reg", seeds=(0,)))
    w = within_strategy(rep)
    assert set(w) == {"orb", "vwap_reversion"}
    assert w["orb"]["top"]["avg"] > w["orb"]["all"]["avg"]  # rel_volume signal exists inside each strategy
    so = strategy_only(rep)
    assert set(so) == {"orb", "vwap_reversion"}


@pytest.mark.parametrize("target", netr.TARGETS)
def test_saved_scorer_is_the_predictor_that_was_evaluated(tmp_path, monkeypatch, target):
    """The threshold and calibration come from seed-averaged predictions, so the saved scorer must
    average the same seeds."""
    monkeypatch.setattr(model_mod, "MODEL_DIR", tmp_path)
    ds = net_dataset(n_days=80)
    v = netr.Variant(target, target=target, seeds=(0, 1, 2))
    rep = netr.run(ds, v)
    models = netr.fit_final(ds, v)
    save_model(models, rep.to_dict(), "syn", version="v3", features=v.features, score_type=target, calibration=rep.iso)
    te = netr.dev_only(ds).tail(25)
    raw, per_seed, _ = netr.fit_predict(v, netr.dev_only(ds), te)
    iso = netr.IsotonicRegression(out_of_bounds="clip").fit(rep.iso["x"], rep.iso["y"]) if rep.iso else None
    want = netr.raw_to_score(v, raw, te, iso)
    sc = Scorer.load()
    got = [sc.score_features({f: row[f"x_{f}"] for f in v.features}).expected_r for _, row in te.iterrows()]
    np.testing.assert_allclose(got, want, atol=1e-4)
    assert np.abs(per_seed[0] - raw).max() > 1e-3  # one seed alone is a different predictor
    meta = sc.meta["provenance"]
    assert meta["seeds"] == [0, 1, 2] and set(meta["model_sha256"]) == {"model.txt", "model-1.txt", "model-2.txt"}
    (tmp_path / "v3" / "model-2.txt").write_text("damaged")
    with pytest.raises(ValueError, match="model-2.txt"):
        Scorer.load()


def test_per_strategy_variant_cannot_be_saved():
    with pytest.raises(ValueError, match="per-strategy"):
        netr.fit_final(net_dataset(n_days=20), netr.Variant("p", per_strategy=True))
