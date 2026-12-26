"""Model registry and scoring with SHAP explanations.

Each trained model lives in backend/models/<version>/ as model.txt (LightGBM booster) plus
meta.json (features, threshold, training window, evaluation report). models/latest.txt names
the default version. Proposals record which version scored them.

SHAP values come from LightGBM's built-in TreeSHAP (`pred_contrib=True`): one contribution per
feature in log-odds space, plus a bias term; they sum exactly to the model's raw output.

A version can hold several models that differ only in their random seed. Their predictions are averaged,
as in the evaluation. The SHAP values shown are then averages too, and their sum is close to, but not
exactly, the log-odds of the averaged probability.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from ..config import BACKEND
from ..provenance import file_sha256, git_revision, library_versions
from .features import FEATURE_LABELS, FEATURES

MODEL_DIR = BACKEND / "models"

# What the score and the probability mean for each score_type. Shown to the trader as is.
SCORE_LABELS = {
    "gross_cls": "expected R before costs",
    "net_cls": "probability of a net win",
    "net_reg": "expected net R",
    "net_cls_iso": "expected net R",
}
PROBABILITY_LABELS = {"gross_cls": "probability target first"}  # the others predict net R > 0


@dataclass
class Contribution:
    feature: str
    label: str
    value: float | None
    contribution: float  # log-odds; positive pushes toward "target first"


@dataclass
class MLResult:
    probability: float
    expected_r: float
    threshold: float
    passed: bool
    model_version: str
    contributions: list[Contribution] = field(default_factory=list)
    base_value: float = 0.0
    score_label: str = "expected R"
    probability_label: str = "probability target first"
    model_sha256: str | None = None
    # every model input, unrounded, so the score and its SHAP values can be recomputed later
    inputs: dict[str, float | None] = field(default_factory=dict)

    @property
    def score(self) -> float:
        return self.expected_r

    def to_dict(self) -> dict:
        d = asdict(self)
        d["score"] = self.score  # key the proposal store copies into its column
        return d


def new_version() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def save_model(
    model: lgb.LGBMModel | list[lgb.LGBMModel],
    report: dict,
    dataset_name: str,
    version: str | None = None,
    features: list[str] | None = None,
    score_type: str = "gross_cls",
    calibration: dict | None = None,
) -> Path:
    """score_type: gross_cls (p*RR-(1-p)), net_cls (p), net_reg (predicted net R) or
    net_cls_iso (p mapped to expected net R by `calibration` = {"x": [...], "y": [...]})."""
    version = version or new_version()
    d = MODEL_DIR / version
    d.mkdir(parents=True, exist_ok=True)
    models = model if isinstance(model, list) else [model]
    files = ["model.txt", *(f"model-{i}.txt" for i in range(1, len(models)))]
    for m, name in zip(models, files):
        m.booster_.save_model(str(d / name))
    from .dataset import DATASET_DIR

    meta = {
        "version": version,
        "features": features or FEATURES,
        "threshold": report["threshold"],
        "score_type": score_type,
        "calibration": calibration,
        "dataset": dataset_name,
        "created_at": datetime.now().isoformat(),
        "provenance": {
            "git": git_revision(),
            "dataset_sha256": file_sha256(DATASET_DIR / f"{dataset_name}.parquet"),
            "model_sha256": {name: file_sha256(d / name) for name in files},
            "params": models[0].get_params(),
            "seeds": [m.get_params().get("random_state") for m in models],
            "versions": library_versions(),
        },
        "report": report,
    }
    (d / "meta.json").write_text(json.dumps(meta, indent=2, default=_json_default))
    (MODEL_DIR / "latest.txt").write_text(version)
    return d


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return str(o)


def latest_version() -> str | None:
    f = MODEL_DIR / "latest.txt"
    return f.read_text().strip() if f.exists() else None


class Scorer:
    def __init__(self, boosters: list[lgb.Booster], meta: dict) -> None:
        self.boosters = boosters
        self.meta = meta
        self.features: list[str] = meta["features"]
        self.threshold: float = float(meta["threshold"])
        self.version: str = meta["version"]
        self.score_type: str = meta.get("score_type", "gross_cls")
        self.sha256: str | None = None
        cal = meta.get("calibration") or {}
        self.cal_x = np.asarray(cal.get("x", []), dtype=float)
        self.cal_y = np.asarray(cal.get("y", []), dtype=float)

    @classmethod
    def load(cls, version: str | None = None) -> Scorer:
        version = version or latest_version()
        if not version:
            raise FileNotFoundError("No trained model. Run `daytrader train` first.")
        d = MODEL_DIR / version
        meta = json.loads((d / "meta.json").read_text())
        want = (meta.get("provenance") or {}).get("model_sha256") or {"model.txt": None}  # None: older model, no hash
        got = {name: file_sha256(d / name) for name in want}
        # Before LightGBM parses anything: a damaged file can abort the whole process, and a crafted one
        # can write outside its memory (CVE-2026-92786, no fixed release yet).
        for name, sha in want.items():
            if got[name] is None or (sha and sha != got[name]):
                raise ValueError(f"model {version}: {name} is missing or does not match the hash in meta.json")
        s = cls([lgb.Booster(model_file=str(d / name)) for name in want], meta)
        s.sha256 = got["model.txt"] if len(got) == 1 else hashlib.sha256("".join(got.values()).encode()).hexdigest()
        return s

    def score_features(self, feats: dict[str, float], top_n: int = 6) -> MLResult:
        x = pd.DataFrame([[feats.get(k, np.nan) for k in self.features]], columns=self.features, dtype=float)
        contribs = np.array([b.predict(x, pred_contrib=True)[0] for b in self.boosters])
        contrib, raws = contribs.mean(0), contribs.sum(1)
        if self.score_type == "net_reg":
            # Regression output is already expected net R; there is no probability.
            p, er = float("nan"), float(raws.mean())
        else:
            p = float((1.0 / (1.0 + np.exp(-raws))).mean())  # average the probabilities, not the log-odds
            if self.score_type == "net_cls_iso" and len(self.cal_x):
                er = float(np.interp(p, self.cal_x, self.cal_y))
            elif self.score_type == "net_cls":
                er = p
            else:
                rr = feats.get("reward_risk", float("nan"))
                er = p * rr - (1 - p)
        order = np.argsort(-np.abs(contrib[:-1]))[:top_n]
        contributions = [
            Contribution(
                feature=self.features[j],
                label=FEATURE_LABELS.get(self.features[j], self.features[j]),
                value=None if pd.isna(x.iat[0, j]) else round(float(x.iat[0, j]), 4),
                contribution=round(float(contrib[j]), 4),
            )
            for j in order
        ]
        return MLResult(
            probability=round(p, 4),
            expected_r=round(float(er), 4),
            threshold=self.threshold,
            passed=bool(er >= self.threshold),
            model_version=self.version,
            contributions=contributions,
            base_value=round(float(contrib[-1]), 4),
            score_label=SCORE_LABELS.get(self.score_type, "expected R"),
            probability_label=PROBABILITY_LABELS.get(self.score_type, "probability of a net win"),
            model_sha256=self.sha256,
            inputs={k: None if pd.isna(v) else float(v) for k, v in x.iloc[0].items()},
        )
