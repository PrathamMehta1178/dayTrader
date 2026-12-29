"""What a market order really pays, from the bid and ask. Small on purpose: this is the heart of R15.

Example: bid 99.99, ask 100.01. The middle (mid) is 100.00. Buying $10,000 and selling at once loses 0.02 a share = 2 bps = $2.
"""

from __future__ import annotations

from datetime import date

import numpy as np

from .exp_r15 import MAX_GAP_BPS, SIZE_IN_SHARES_FROM


def usable(bid, ask):
    """True where the quote is real: both sides there, not crossed, and not a placeholder with an absurd gap."""
    bid, ask = np.asarray(bid, float), np.asarray(ask, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (bid > 0) & (ask >= bid) & (gap_bps(bid, ask) <= MAX_GAP_BPS)


def gap_bps(bid, ask):
    """The bid-ask gap in bps of the mid price: the cost of buying and selling at the same moment."""
    bid, ask = np.asarray(bid, float), np.asarray(ask, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (ask - bid) / ((ask + bid) / 2) * 1e4


def market_price(buy, bid, ask):
    """A market buy pays the ask, a market sale gets the bid."""
    return np.where(buy, ask, bid)


def trade_bps(side, entry, exit_):
    """Profit of a trade in bps of its entry price. side = +1 long, -1 short."""
    return side * (np.asarray(exit_, float) - entry) / entry * 1e4


def shares_shown(size: float, day: date) -> float:
    """Quoted size in shares. Alpaca reports hundreds of shares before 2025-11-03 and shares from then on."""
    return size if day >= SIZE_IN_SHARES_FROM else size * 100
