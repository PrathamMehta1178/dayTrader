from .base import Check, Setup, Strategy
from .orb import OpeningRangeBreakout
from .vwap_reversion import VWAPReversion


def default_strategies() -> list[Strategy]:
    return [OpeningRangeBreakout(), VWAPReversion()]


__all__ = ["Check", "Setup", "Strategy", "OpeningRangeBreakout", "VWAPReversion", "default_strategies"]
