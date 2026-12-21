"""Strategy interface and the decision-trail data model.

A strategy looks at prepared bars up to row i and either returns None or a Setup.
Every Setup carries the list of Checks it evaluated, with the actual values and
thresholds, so the trader can see exactly why it fired.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import pandas as pd

Side = Literal["long", "short"]


@dataclass
class Check:
    name: str
    passed: bool
    value: Any
    threshold: str
    detail: str = ""


@dataclass
class Setup:
    symbol: str
    strategy: str
    side: Side
    timestamp: pd.Timestamp
    entry: float
    stop: float
    target: float
    checks: list[Check] = field(default_factory=list)
    features: dict[str, float] = field(default_factory=dict)

    @property
    def risk_per_share(self) -> float:
        return abs(self.entry - self.stop)

    @property
    def reward_risk(self) -> float:
        r = self.risk_per_share
        return abs(self.target - self.entry) / r if r > 0 else 0.0

    def to_dict(self) -> dict:
        d = asdict(self)
        d["timestamp"] = self.timestamp.isoformat()
        d["reward_risk"] = round(self.reward_risk, 2)
        return d


class CheckList:
    """Collects checks; a setup fires only if every check passed."""

    def __init__(self) -> None:
        self.items: list[Check] = []

    def add(self, name: str, passed: bool, value: Any, threshold: str, detail: str = "") -> bool:
        if isinstance(value, float):
            value = round(value, 4)
        self.items.append(Check(name, bool(passed), value, threshold, detail))
        return bool(passed)

    @property
    def all_passed(self) -> bool:
        return bool(self.items) and all(c.passed for c in self.items)


class Strategy(ABC):
    name: str = "base"

    @abstractmethod
    def evaluate(self, df: pd.DataFrame, i: int, symbol: str) -> Setup | None:
        """Evaluate the bar at position i using only rows <= i."""

    def scan(self, df: pd.DataFrame, symbol: str, start: pd.Timestamp | None = None) -> list[Setup]:
        """Run evaluate() over every bar (from `start`), keeping the first setup per
        (day, side): one signal per strategy per direction per session."""
        setups: list[Setup] = []
        seen: set[tuple] = set()
        first = 0 if start is None else int(df.index.searchsorted(start))
        for i in range(max(first, 1), len(df)):
            s = self.evaluate(df, i, symbol)
            if s is None:
                continue
            key = (s.timestamp.date(), s.side)
            if key in seen:
                continue
            seen.add(key)
            setups.append(s)
        return setups


def base_features(row: pd.Series) -> dict[str, float]:
    keys = ["rel_volume", "vwap_dev_pct", "rsi", "atr_pct", "or_width_pct", "minutes_since_open"]
    return {k: float(row[k]) for k in keys if k in row and pd.notna(row[k])}
