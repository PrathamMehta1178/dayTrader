"""The only place that talks to Alpaca's trading API.

dayTrader trades with fake money only. This module always connects to Alpaca's paper
environment and refuses keys that look like live keys. There is deliberately no
setting that turns real-money trading on. Every other module must get its client
from `get_trading_client()`; a test enforces that.
"""

from __future__ import annotations

from functools import lru_cache

from .config import get_settings

PAPER_ONLY = True
LIVE_KEY_PREFIX = "AK"  # Alpaca live keys start with AK, paper keys with PK


class LiveTradingRefused(RuntimeError):
    """Raised when anything tries to trade outside the paper environment."""


def check_paper_keys(api_key: str) -> None:
    if not api_key:
        raise RuntimeError("ALPACA_API_KEY is not set. Copy .env.example to .env and add your PAPER keys.")
    if api_key.upper().startswith(LIVE_KEY_PREFIX):
        raise LiveTradingRefused(
            "These look like live (real-money) Alpaca keys. dayTrader only uses paper trading: "
            "create keys under Paper Trading in the Alpaca dashboard."
        )


@lru_cache
def get_trading_client():
    from alpaca.trading.client import TradingClient

    s = get_settings()
    check_paper_keys(s.alpaca_api_key)
    return TradingClient(s.alpaca_api_key, s.alpaca_secret_key, paper=PAPER_ONLY)


PAPER_BASE_URL = "https://paper-api.alpaca.markets"


def assert_paper_client(client) -> None:
    """Refuse to send orders through anything but a paper client. Every code path that
    writes to the broker (submit, cancel, close) calls this right before the call, as a
    second line of defence behind `get_trading_client()` always passing paper=True."""
    base = getattr(client, "_base_url", None)
    base = getattr(base, "value", base)  # alpaca BaseURL enum -> str
    if str(base or "").rstrip("/") != PAPER_BASE_URL:
        raise LiveTradingRefused(
            f"refusing to place or change orders: the trading client is not connected to the paper "
            f"environment ({base!r}). dayTrader only trades with fake money."
        )
