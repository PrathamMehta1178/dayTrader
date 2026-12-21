from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

NY = "America/New_York"


def make_day(day: str, closes, volume=1000.0, spread=0.05, opens=None) -> pd.DataFrame:
    """Synthetic regular-hours session. `closes` may be shorter than 390; it is padded
    with the last value."""
    closes = list(closes) + [closes[-1]] * (390 - len(closes))
    closes = np.asarray(closes, dtype=float)
    idx = pd.date_range(f"{day} 09:30", periods=390, freq="1min", tz=NY)
    o = np.asarray(opens, dtype=float) if opens is not None else np.r_[closes[0], closes[:-1]]
    if len(o) < 390:
        o = np.r_[o, closes[len(o):]]
    vol = np.full(390, volume) if np.isscalar(volume) else np.r_[volume, np.full(390 - len(volume), volume[-1])]
    return pd.DataFrame(
        {
            "open": o,
            "high": np.maximum(o, closes) + spread,
            "low": np.minimum(o, closes) - spread,
            "close": closes,
            "volume": vol,
        },
        index=idx,
    )


def history(n_days: int = 12, end: str = "2026-12-01", price: float = 100.0) -> pd.DataFrame:
    days = pd.bdate_range(end=pd.Timestamp(end) - pd.Timedelta(days=1), periods=n_days)
    return pd.concat([make_day(d.date().isoformat(), [price]) for d in days])


@pytest.fixture
def hist():
    return history()
