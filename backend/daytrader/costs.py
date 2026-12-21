"""Trading cost model, shared by labeling, backtests and research.

Per-side slippage (as a fraction of price) is the larger of:
- a fixed floor in basis points (covers half-spread + small market impact on liquid names), and
- a fraction of the stock's typical 1-minute range (ATR%), so jumpy or wide-spread names cost more.

Commission is zero at Alpaca. Costs are paid on entry (market at next bar's open) and on stop or
time exits (market orders); target exits are resting limits and pay none.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CostModel:
    min_bps: float = 2.0
    atr_frac: float = 0.1  # share of the 1-min ATR paid per side

    def slippage_bps(self, atr_pct: float | None) -> float:
        """Per-side slippage in bps for a stock whose 1-min ATR is `atr_pct` % of price."""
        if atr_pct is None or atr_pct != atr_pct:  # None or NaN
            return self.min_bps
        return max(self.min_bps, self.atr_frac * atr_pct * 100)


ZERO_COST = CostModel(min_bps=0.0, atr_frac=0.0)
DEFAULT_COST = CostModel()
