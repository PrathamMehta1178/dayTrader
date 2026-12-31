"""Do predicted probabilities match how often the event happened?"""

from __future__ import annotations

import numpy as np


def reliability(p: np.ndarray, y: np.ndarray, bins: int = 10) -> dict | None:
    """Brier score against always predicting this sample's base rate, plus equal-count bins of
    predicted vs observed frequency. `skill` <= 0: no better than the base rate. None if empty."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    ok = np.isfinite(p) & np.isfinite(y)
    p, y = p[ok], y[ok]
    if not len(p):
        return None
    brier, base = float(np.mean((p - y) ** 2)), float(np.mean((y.mean() - y) ** 2))
    groups = [g for g in np.array_split(np.argsort(p, kind="stable"), bins) if len(g)]
    table = [{"n": len(g), "predicted": float(p[g].mean()), "observed": float(y[g].mean())} for g in groups]
    return {
        "n": len(p),
        "brier": brier,
        "brier_base_rate": base,
        "skill": 1 - brier / base if base > 0 else float("nan"),
        "mean_predicted": float(p.mean()),
        "observed": float(y.mean()),
        "calibration_error": float(sum(b["n"] * abs(b["predicted"] - b["observed"]) for b in table) / len(p)),
        "bins": table,
    }
