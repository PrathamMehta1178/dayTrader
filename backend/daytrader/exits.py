"""Exit policies: how an open trade is managed after entry.

`ml.labeling.label_setup` is today's exit (fixed stop, fixed target, time limit). An `ExitPolicy`
generalizes it with optional rules, all measured in R (the setup's planned risk per share):

- partial: at +`partial_at_r` R, sell `partial_frac` of the position with a resting limit; if
  `breakeven_after_partial`, the stop on the rest moves to the entry price.
- trailing: once the trade has been `trail_after_r` R in favour, the stop trails the best price
  seen so far by `trail_r` R (never loosening).
- time stop: `max_bars` caps the holding time (market exit at that bar's close); `stale_bars` exits
  at the close of bar `stale_bars` if the trade has not yet reached +`stale_min_r` R.

`ExitPolicy()` (no rules) reproduces `label_setup` exactly (tested). Conventions are conservative,
like `label_setup`:
- Bars are walked from the bar after the signal, same session, until `exit_minutes_before_close`.
- On each bar, the stop is checked first (a gap through it exits at the open, worse than the stop).
  A bar touching both the stop and a profit level counts as the stop.
- Stop moves (breakeven, trailing) decided on a bar take effect from the next bar, because the order
  of prices within a 1-minute bar is unknown.

The result is a list of legs (fraction of the position, price, kind, bar position). Kinds "target"
and "partial" are resting limits (no slippage); "stop", "trail", "breakeven" and "time" are market
orders and pay slippage (applied by `backtest.simulate_fill`).
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .strategies.base import Setup

LIMIT_KINDS = ("target", "partial")


@dataclass(frozen=True)
class Leg:
    frac: float
    price: float
    kind: str  # target | partial | stop | breakeven | trail | time
    j: int  # bar position in df


@dataclass(frozen=True)
class ExitResult:
    legs: tuple[Leg, ...]
    entry_index: int  # position of the signal bar

    @property
    def last(self) -> Leg:
        return self.legs[-1]

    @property
    def outcome(self) -> str:
        """Final leg's kind, prefixed with "partial+" when a partial was taken. Plain
        target/stop/time when the policy has no rules (same as label_setup)."""
        kinds = [leg.kind for leg in self.legs]
        return "+".join(kinds) if len(kinds) > 1 else kinds[0]

    def avg_price(self, slippage: float = 0.0, long: bool = True) -> float:
        """Size-weighted exit price, with `slippage` (fraction) against us on market legs."""
        tot = 0.0
        for leg in self.legs:
            px = leg.price
            if leg.kind not in LIMIT_KINDS:
                px = px * (1 - slippage) if long else px * (1 + slippage)
            tot += leg.frac * px
        return tot

    def r_multiple(self, setup: Setup) -> float:
        sign = 1.0 if setup.side == "long" else -1.0
        return (self.avg_price(0.0, setup.side == "long") - setup.entry) * sign / setup.risk_per_share


@dataclass(frozen=True)
class ExitPolicy:
    partial_at_r: float | None = None
    partial_frac: float = 0.5
    breakeven_after_partial: bool = True
    trail_after_r: float | None = None
    trail_r: float = 1.0
    max_bars: int | None = None  # None = the caller's max_bars (120 by default)
    stale_bars: int | None = None
    stale_min_r: float = 0.5

    @property
    def is_default(self) -> bool:
        return self == ExitPolicy()

    def run(
        self, setup: Setup, df: pd.DataFrame, max_bars: int = 120, exit_minutes_before_close: int = 5
    ) -> ExitResult | None:
        if setup.timestamp not in df.index or setup.risk_per_share <= 0:
            return None
        i = df.index.get_loc(setup.timestamp)
        day = setup.timestamp.date()
        long = setup.side == "long"
        sign = 1.0 if long else -1.0
        entry, target, risk = setup.entry, setup.target, setup.risk_per_share
        stop = setup.stop
        stop_kind = "stop"
        max_bars = self.max_bars if self.max_bars is not None else max_bars

        o_ = df["open"].to_numpy()
        h_ = df["high"].to_numpy()
        l_ = df["low"].to_numpy()
        c_ = df["close"].to_numpy()
        mtc = df["minutes_to_close"].to_numpy() if "minutes_to_close" in df.columns else None
        dates = df.index.date

        partial_px = entry + sign * self.partial_at_r * risk if self.partial_at_r is not None else None
        remaining = 1.0
        legs: list[Leg] = []
        best = entry  # most favourable price seen on completed bars

        def beyond(px: float, level: float) -> bool:  # px at/through a level in our favour
            return px >= level if long else px <= level

        def against(px: float, level: float) -> bool:  # px at/through a level against us
            return px <= level if long else px >= level

        def done(price: float, kind: str, j: int) -> ExitResult:
            legs.append(Leg(remaining, float(price), kind, j))
            return ExitResult(tuple(legs), i)

        last = None
        for j in range(i + 1, min(len(df), i + 1 + max_bars)):
            if dates[j] != day:
                break
            if mtc is not None and mtc[j] <= exit_minutes_before_close:
                break
            last = j
            o, h, lo = o_[j], h_[j], l_[j]
            fav, adv = (h, lo) if long else (lo, h)
            # 1) gaps at the open
            if against(o, stop):
                return done(o, stop_kind, j)
            if beyond(o, target):
                return done(o, "target", j)
            if partial_px is not None and remaining == 1.0 and beyond(o, partial_px):
                legs.append(Leg(self.partial_frac, float(o), "partial", j))
                remaining = 1.0 - self.partial_frac
                partial_hit_now = True
            else:
                partial_hit_now = False
            # 2) intrabar: stop first (conservative), then profit levels
            if against(adv, stop):
                return done(stop, stop_kind, j)
            if beyond(fav, target):
                return done(target, "target", j)
            if partial_px is not None and remaining == 1.0 and beyond(fav, partial_px):
                legs.append(Leg(self.partial_frac, float(partial_px), "partial", j))
                remaining = 1.0 - self.partial_frac
                partial_hit_now = True
            # 3) stale-trade time stop at this bar's close
            if self.stale_bars is not None and j - i >= self.stale_bars:
                best_r = (max(best, fav) - entry) / risk if long else (entry - min(best, fav)) / risk
                if best_r < self.stale_min_r:
                    return done(c_[j], "time", j)
            # 4) stop moves, effective from the next bar
            best = max(best, h) if long else min(best, lo)
            if partial_hit_now and self.breakeven_after_partial and against(stop, entry):
                stop, stop_kind = entry, "breakeven"
            if self.trail_after_r is not None and (best - entry) * sign >= self.trail_after_r * risk:
                trail = best - sign * self.trail_r * risk
                if beyond(trail, stop) and trail != stop:
                    stop, stop_kind = trail, "trail"

        if last is None:
            return None
        return done(c_[last], "time", last)
