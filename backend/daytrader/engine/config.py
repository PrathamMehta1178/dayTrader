"""Engine configuration: which strategies may propose, the model gate, the daily budget."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from ..risk import RiskConfig


def _names(csv: str) -> frozenset[str]:
    return frozenset(x.strip() for x in csv.split(",") if x.strip())


@dataclass(frozen=True)
class EngineConfig:
    # Gate 1. A strategy is `enabled_for_live` only if named here. Default: none, because no
    # strategy has met the success criteria in docs/RESEARCH.md. Every other strategy runs
    # in shadow mode: its signals are stored as SHADOW rows, never shown as trades.
    enabled_for_live: frozenset[str] = frozenset()
    # Gate 2. Model version to load ("latest" = models/latest.txt). None disables the model
    # gate on purpose (it then passes with score None). If a model is configured but cannot
    # be loaded, the gate FAILS, so a missing model means shadow, never a silent pass.
    model: str | None = "latest"
    min_score: float | None = None  # override the model's own threshold
    # Gate 3. Risk limits; pending proposals always count toward max_open_positions here.
    risk: RiskConfig = field(default_factory=RiskConfig)
    # Gate 4. At most k proposals (non-SHADOW rows) per session, first come first served.
    daily_budget: int = 3
    proposal_ttl_minutes: float = 5.0
    # Expire a pending proposal early when price has run this many R from the planned entry
    # (either way) or traded through the stop. 0 disables.
    max_drift_r: float = 0.5
    # How often the engine moves TTL-elapsed proposals to EXPIRED (on the engine clock).
    expire_every_seconds: float = 30.0

    def enabled(self, strategy: str) -> bool:
        return strategy in self.enabled_for_live

    @classmethod
    def from_settings(cls, settings=None, **overrides) -> EngineConfig:
        if settings is None:
            from ..config import get_settings

            settings = get_settings()
        model = settings.engine_model.strip()
        cfg = cls(
            enabled_for_live=_names(settings.engine_enabled_strategies),
            model=None if model.lower() in ("", "none") else model,
            risk=RiskConfig.from_settings(settings),
            daily_budget=settings.engine_daily_budget,
            proposal_ttl_minutes=settings.engine_proposal_ttl_minutes,
            max_drift_r=settings.engine_max_drift_r,
        )
        return replace(cfg, **overrides) if overrides else cfg

    def summary(self) -> dict:
        return {
            "enabled_for_live": sorted(self.enabled_for_live),
            "model": self.model,
            "min_score": self.min_score,
            "daily_budget": self.daily_budget,
            "proposal_ttl_minutes": self.proposal_ttl_minutes,
            "max_drift_r": self.max_drift_r,
            "max_open_positions": self.risk.max_open_positions,
            "no_entry_minutes_before_close": self.risk.no_entry_minutes_before_close,
        }
