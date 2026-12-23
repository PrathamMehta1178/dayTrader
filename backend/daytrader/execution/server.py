"""The app `daytrader serve` runs: the dashboard API with approval re-validation (#27),
paper bracket execution and order sync (#28), and the halt watcher (#59) wired in.

`api.app.create_app()` stays free of network defaults so tests can build it with fakes;
this factory adds the Alpaca-backed pieces. Paper only: every broker client comes from
`broker.get_trading_client()`.
"""

from __future__ import annotations

import logging

from fastapi import FastAPI

from ..api.app import _default_session_factory, create_app
from ..config import get_settings
from ..market_status import AlpacaMarketStatus
from .alpaca import HaltWatcher, PaperExecutor
from .revalidate import Revalidator

log = logging.getLogger("daytrader.execution")

HALT_CHECK_SECONDS = 30.0


def create_server_app() -> FastAPI:
    settings = get_settings()
    sf = _default_session_factory(settings)
    market = AlpacaMarketStatus()
    revalidator = Revalidator.from_settings(settings, market)
    background: list = [(HALT_CHECK_SECONDS, HaltWatcher(sf, lambda sym: market(sym, full=False)).tick)]
    on_approved = None
    if settings.execution_enabled:
        executor = PaperExecutor.from_settings(sf, settings)
        on_approved = executor.submit
        background.append((settings.execution_sync_seconds, executor.sync))
    else:
        log.warning("EXECUTION_ENABLED=false: approvals change status only, no paper orders are sent")
    # explanations + email alerts (#18/#30/#31): create_app only defaults this on when it builds
    # its own session factory, so turn it on explicitly for the real server.
    followup = settings.explain_enabled or settings.notify_enabled
    return create_app(
        settings, sf, revalidator=revalidator, on_approved=on_approved, background=background, followup=followup
    )
