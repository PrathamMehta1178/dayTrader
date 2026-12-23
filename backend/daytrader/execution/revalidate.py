"""Approval re-validation (#27): re-check price and risk right before PROPOSED -> APPROVED.

A proposal can sit for minutes before the trader decides. On approve, the latest trade
price is fetched and checked against the plan, and the risk engine runs again against the
current account (positions, daily loss, buying power) and the symbol checks of #59:

    price_available   a latest trade price was returned
    price_fresh       it is at most `max_price_age_seconds` old (else halt or no data)
    approval_cutoff   at least `approval_cutoff_minutes` (default 10: 15:50 ET, 12:50 on a
                      half day) before today's close (#33): the end-of-day flatten follows
    stop_not_hit      price has not traded through the stop
    target_not_hit    price has not reached the target (the move is gone)
    drift             |price - entry| / R <= max_drift_r
    risk              risk.evaluate passes at the planned entry (or at the current price
                      for market entries), pending proposals counted like the engine does
    size              shares = min(proposed, risk re-check); a trader override must be
                      between 1 and the risk re-check's size

Outcome: "expire" if the price checks or the cutoff show the plan is stale (the proposal is moved to
EXPIRED: it cannot become valid again), "refuse" if anything else failed (the proposal stays
PROPOSED; e.g. a position closes and frees a slot), "ok" otherwise.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from typing import Any

import pandas as pd

from ..risk import AccountState, RiskConfig, evaluate
from ..strategies.base import Check, Setup

NY = "America/New_York"
PRICE_CHECKS = ("stop_not_hit", "target_not_hit", "drift")
STALE_CHECKS = (*PRICE_CHECKS, "approval_cutoff")  # failing any of these expires the proposal

PriceFn = Callable[[str], tuple[float | None, datetime | None]]
AccountFn = Callable[[list[str]], AccountState]
MinutesToCloseFn = Callable[[datetime], float | None]


@dataclass
class Revalidation:
    outcome: str  # ok | expire | refuse
    checks: list[Check]
    price: float | None
    price_at: datetime | None
    shares: int
    checked_at: datetime
    risk: dict[str, Any] | None = None
    errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.outcome == "ok"

    @property
    def reasons(self) -> list[str]:
        return [f"{c.name}: {c.detail}" if c.detail else c.name for c in self.checks if not c.passed]

    def message(self) -> str:
        if self.ok:
            return f"re-check ok at {self.price}: {self.shares} shares"
        return "; ".join(self.reasons)

    def to_dict(self) -> dict[str, Any]:
        return {
            "outcome": self.outcome,
            "checked_at": self.checked_at.isoformat(),
            "price": self.price,
            "price_at": self.price_at.isoformat() if self.price_at else None,
            "shares": self.shares,
            "checks": [asdict(c) for c in self.checks],
            "risk": self.risk,
            "errors": list(self.errors),
        }


def calendar_minutes_to_close(now: datetime) -> float | None:
    """Minutes until today's close per the Alpaca calendar; None outside a session."""
    from ..data.calendar import sessions

    ts = pd.Timestamp(now).tz_convert(NY)
    today = [s for s in sessions(ts.date(), ts.date()) if s.day == ts.date()]
    if not today:
        return None
    sess = today[0]
    open_dt = pd.Timestamp.combine(sess.day, sess.open).tz_localize(NY)
    close_dt = pd.Timestamp.combine(sess.day, sess.close).tz_localize(NY)
    if ts < open_dt or ts >= close_dt:
        return None
    return (close_dt - ts).total_seconds() / 60


class Revalidator:
    def __init__(
        self,
        *,
        price: PriceFn,
        account: AccountFn,
        minutes_to_close: MinutesToCloseFn = calendar_minutes_to_close,
        risk_config: RiskConfig | None = None,
        max_drift_r: float = 0.25,
        max_price_age_seconds: float = 300,
        entry_type: str = "limit",
        approval_cutoff_minutes: float | None = 10,
    ) -> None:
        self.price = price
        self.account = account
        self.minutes_to_close = minutes_to_close
        cfg = risk_config or RiskConfig.from_settings()
        # same rule as the engine: pending proposals are positions we may soon hold
        self.risk_config = replace(cfg, count_pending_toward_max_positions=True)
        self.max_drift_r = max_drift_r
        self.max_price_age_seconds = max_price_age_seconds
        self.entry_type = entry_type
        self.approval_cutoff_minutes = approval_cutoff_minutes

    @classmethod
    def from_settings(cls, settings=None, market_status=None) -> Revalidator:
        from ..config import get_settings
        from ..market_status import AlpacaMarketStatus, latest_trade
        from ..risk import account_state_from_alpaca

        s = settings or get_settings()
        ms = market_status or AlpacaMarketStatus()

        def account(pending: list[str]) -> AccountState:
            acct = account_state_from_alpaca(pending_proposal_symbols=pending)
            acct.market_status = ms
            return acct

        return cls(
            price=lambda sym: latest_trade(sym),
            account=account,
            risk_config=RiskConfig.from_settings(s),
            max_drift_r=s.approve_max_drift_r,
            max_price_age_seconds=s.halt_stale_seconds,
            entry_type=s.execution_entry_type,
            approval_cutoff_minutes=s.eod_approval_cutoff_minutes_before_close,
        )

    def __call__(
        self,
        p: Any,
        now: datetime,
        other_active_symbols: list[str],
        shares_override: int | None = None,
    ) -> Revalidation:
        """Re-check proposal `p` (a Proposal row or anything with the same attributes).
        `other_active_symbols`: symbols of the *other* pending/approved/open proposals."""
        checks: list[Check] = []
        errors: list[str] = []
        long = p.side == "long"
        risk_ps = abs(p.entry - p.stop)

        mtc: float | None = None
        mtc_error: str | None = None
        try:
            mtc = self.minutes_to_close(now)
        except Exception as e:
            mtc_error = f"market calendar failed: {type(e).__name__}: {e}"
            errors.append(mtc_error)
        if self.approval_cutoff_minutes is not None:
            cutoff = self.approval_cutoff_minutes
            if mtc_error is not None:
                checks.append(Check("approval_cutoff_known", False, None, f">= {cutoff:g} min before the close", mtc_error))
            else:
                ok_cut = mtc is not None and mtc >= cutoff
                checks.append(Check(
                    "approval_cutoff", ok_cut, None if mtc is None else round(mtc, 1),
                    f">= {cutoff:g} min before the close",
                    "" if ok_cut else "market is closed" if mtc is None
                    else f"{mtc:.1f} min to the close: no new entries this late (end-of-day flatten follows)",
                ))  # fmt: skip

        price, price_at = None, None
        try:
            price, price_at = self.price(p.symbol)
        except Exception as e:
            errors.append(f"price lookup failed: {type(e).__name__}: {e}")
        checks.append(Check(
            "price_available", price is not None, price, "a latest trade price",
            "" if price is not None else (errors[-1] if errors else "no latest trade returned"),
        ))  # fmt: skip
        if price is None:
            stale = any(not c.passed and c.name in STALE_CHECKS for c in checks)
            return Revalidation("expire" if stale else "refuse", checks, None, None, 0, now, None, errors)

        age = (now - price_at).total_seconds() if price_at is not None else None
        fresh = age is not None and age <= self.max_price_age_seconds
        checks.append(Check(
            "price_fresh", fresh, None if age is None else round(age, 1), f"<= {self.max_price_age_seconds:.0f}s old",
            "" if fresh else "latest trade is too old: market closed, halted, or no data",
        ))  # fmt: skip

        through = price <= p.stop if long else price >= p.stop
        checks.append(Check(
            "stop_not_hit", not through, price, f"{'above' if long else 'below'} stop {p.stop:.2f}",
            f"price {price:.2f} traded through the stop {p.stop:.2f}" if through else "",
        ))  # fmt: skip
        hit_target = price >= p.target if long else price <= p.target
        checks.append(Check(
            "target_not_hit", not hit_target, price, f"{'below' if long else 'above'} target {p.target:.2f}",
            f"price {price:.2f} already reached the target {p.target:.2f}" if hit_target else "",
        ))  # fmt: skip
        drift = abs(price - p.entry) / risk_ps if risk_ps > 0 else float("inf")
        ok_drift = drift <= self.max_drift_r
        checks.append(Check(
            "drift", ok_drift, round(drift, 3), f"<= {self.max_drift_r}R from entry {p.entry:.2f}",
            "" if ok_drift else f"price {price:.2f} is {drift:.2f}R from entry {p.entry:.2f}",
        ))  # fmt: skip

        risk_d: dict | None = None
        risk_shares = 0
        try:
            acct = self.account(list(other_active_symbols))
            acct.pending_proposal_symbols = sorted(
                {s.upper() for s in acct.pending_proposal_symbols} | {s.upper() for s in other_active_symbols}
            )
            entry = p.entry if self.entry_type == "limit" else price
            setup = Setup(
                p.symbol, p.strategy, p.side, pd.Timestamp(now).tz_convert(NY), float(entry), float(p.stop),
                float(p.target),
            )  # fmt: skip
            if mtc_error is not None:
                raise RuntimeError(mtc_error)
            dec = evaluate(setup, acct, now, mtc, self.risk_config)
            risk_d = dec.to_dict()
            risk_shares = int(dec.sizing.get("shares", 0) or 0) if dec.approved else 0
            checks.append(Check(
                "risk", dec.approved, dec.sizing.get("shares"), "all risk checks pass",
                f"{dec.shares} shares" if dec.approved else "; ".join(dec.block_reasons),
            ))  # fmt: skip
        except Exception as e:
            errors.append(f"account snapshot failed: {type(e).__name__}: {e}")
            checks.append(Check("risk", False, None, "all risk checks pass", errors[-1]))

        shares = min(int(p.shares), risk_shares)
        if shares_override is not None:
            ok_size = 1 <= shares_override <= risk_shares
            checks.append(Check(
                "size", ok_size, shares_override, f"1..{risk_shares} (risk re-check)",
                "trader override" if ok_size else f"override {shares_override} exceeds the risk limit of {risk_shares}",
            ))  # fmt: skip
            if ok_size:
                shares = shares_override
        else:
            checks.append(Check(
                "size", shares >= 1, shares, f"min(proposed {p.shares}, risk re-check {risk_shares})",
                "" if shares == p.shares or shares < 1 else f"reduced from {p.shares} by the risk re-check",
            ))  # fmt: skip

        failed = {c.name for c in checks if not c.passed}
        outcome = "expire" if failed & set(STALE_CHECKS) else "refuse" if failed else "ok"
        return Revalidation(outcome, checks, price, price_at, shares if outcome == "ok" else 0, now, risk_d, errors)

