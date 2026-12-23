"""Live mode: the engine listening to the IEX 1-minute stream, with the real paper
account as its risk snapshot (read-only; the engine never places orders)."""

from __future__ import annotations

import logging
from datetime import timedelta

import pandas as pd

from ..data.live import LiveBarFeed
from .config import EngineConfig
from .core import Engine

log = logging.getLogger("daytrader.engine.live")

NY = "America/New_York"


def paper_account(pending: list[str]):
    from ..market_status import AlpacaMarketStatus
    from ..risk import account_state_from_alpaca

    acct = account_state_from_alpaca(pending_proposal_symbols=pending)
    acct.market_status = AlpacaMarketStatus()  # shortability, SSR, halts, earnings (#59)
    return acct


def build_live(symbols: list[str], config: EngineConfig | None = None) -> tuple[LiveBarFeed, Engine]:
    from ..data.calendar import session_closes

    today = pd.Timestamp.now(tz=NY).date()
    closes = session_closes(today - timedelta(days=60), today)
    engine = Engine(config, account=paper_account, closes=closes, mode="live")
    feed = LiveBarFeed(symbols)
    feed.add_listener(engine.on_bar)
    return feed, engine
