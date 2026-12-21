"""Research universe: ~100 liquid US large/mid caps.

Candidates are a hand-picked list of widely traded names across sectors, then filtered on
data: median close > $10 and median daily dollar volume >= MIN_DOLLAR_VOLUME over the period.

Caveat (survivorship bias): the candidate list is chosen from names that are large and liquid
*today*. Stocks that collapsed or were delisted since 2024 are missing, which flatters long-only
results a little. Intraday strategies that trade both sides are much less affected, but keep it in
mind when reading results.
"""

from __future__ import annotations

import json
from datetime import date

import pandas as pd

from ..config import BACKEND

UNIVERSE_FILE = BACKEND / "research_universe.json"
MIN_PRICE = 10.0
MIN_DOLLAR_VOLUME = 150e6  # median daily $ volume

CANDIDATES = [
    # market ETFs
    "SPY", "QQQ", "IWM",
    # tech / semis / software
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "AVGO", "AMD", "NFLX", "ORCL", "CRM",
    "ADBE", "INTC", "MU", "QCOM", "TXN", "AMAT", "LRCX", "KLAC", "MRVL", "ARM", "SMCI", "PLTR",
    "SNOW", "CRWD", "PANW", "NOW", "SHOP", "UBER", "ABNB", "DASH", "COIN", "HOOD", "MSTR", "PYPL",
    "RBLX", "DELL", "IBM", "CSCO", "ANET", "MDB", "NET", "DDOG", "ZS", "TTD", "APP", "SOFI", "AFRM",
    "RIVN", "SNAP", "PINS", "DKNG",
    # financials
    "JPM", "BAC", "WFC", "C", "GS", "MS", "SCHW", "V", "MA", "AXP",
    # energy
    "XOM", "CVX", "OXY", "SLB", "COP", "HAL",
    # health care
    "UNH", "LLY", "JNJ", "PFE", "MRK", "ABBV", "AMGN", "GILD", "MRNA", "CVS",
    # consumer
    "WMT", "COST", "HD", "LOW", "TGT", "NKE", "SBUX", "MCD", "DIS", "KO", "PEP", "LULU", "CMG",
    # industrials / transport / autos
    "BA", "CAT", "GE", "DE", "UPS", "LMT", "RTX", "F", "GM", "DAL", "UAL", "CCL",
    # telecom
    "T", "VZ", "TMUS",
]


def daily_stats(symbols: list[str], start: date, end: date) -> pd.DataFrame:
    """Median close and median daily dollar volume per symbol, from Alpaca daily bars."""
    from alpaca.data.enums import Adjustment, DataFeed
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame

    from ..data.historical import _client

    req = StockBarsRequest(
        symbol_or_symbols=symbols,
        timeframe=TimeFrame.Day,
        start=pd.Timestamp(start, tz="America/New_York").to_pydatetime(),
        end=pd.Timestamp(end, tz="America/New_York").to_pydatetime(),
        feed=DataFeed.SIP,
        adjustment=Adjustment.SPLIT,
    )
    bars = _client().get_stock_bars(req).df.reset_index()
    bars["dollar_volume"] = bars["close"] * bars["volume"]
    g = bars.groupby("symbol")
    return pd.DataFrame(
        {
            "median_close": g["close"].median(),
            "median_dollar_volume": g["dollar_volume"].median(),
            "days": g["close"].size(),
            "first_day": g["timestamp"].min().dt.date,
        }
    )


def build_universe(start: date, end: date) -> list[str]:
    stats = daily_stats(CANDIDATES, start, end)
    keep = stats[(stats["median_close"] > MIN_PRICE) & (stats["median_dollar_volume"] >= MIN_DOLLAR_VOLUME)]
    syms = sorted(keep.index)
    UNIVERSE_FILE.write_text(
        json.dumps(
            {
                "start": str(start),
                "end": str(end),
                "min_price": MIN_PRICE,
                "min_dollar_volume": MIN_DOLLAR_VOLUME,
                "symbols": syms,
                "dropped": sorted(set(CANDIDATES) - set(syms)),
                "stats": stats.round(2).astype(str).to_dict(orient="index"),
            },
            indent=2,
        )
    )
    return syms


def load_universe() -> list[str]:
    if not UNIVERSE_FILE.exists():
        raise FileNotFoundError("No research universe. Run `daytrader research universe` first.")
    return json.loads(UNIVERSE_FILE.read_text())["symbols"]
