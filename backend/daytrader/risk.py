"""Risk engine: position sizing and account-level limits.

`evaluate()` is pure: it takes a Setup, a snapshot of the account and the clock, and
returns a RiskDecision with the share count, every check it ran (same `Check` shape the
strategies use, so the dashboard renders both tables the same way) and a `sizing` dict
that spells out the arithmetic:

    equity x risk% = $risk;  $risk / risk-per-share = raw shares;  caps applied -> shares

Only `account_state_from_alpaca()` touches the network, through `broker.get_trading_client()`.

Pattern day trader / intraday margin
------------------------------------
Alpaca deprecated `pattern_day_trader` (removed from responses on 2026-07-06 after the
FINRA intraday-margin migration), so this module does not read it, and it does not count
day trades (`daytrade_count`) either. Under the intraday margin rules what limits a day
trader is how much buying power the account has *right now*, so the engine relies on the
buying-power fields of the current alpaca-py `TradeAccount` model:

* `effective_buying_power`: the buying power Alpaca will actually allow after intraday
  margin adjustments. Used for the buying-power cap when present.
* `buying_power`: fallback when `effective_buying_power` is missing (older API/SDK).
* `daytrading_buying_power`, `regt_buying_power`, `intraday_adjustments`: carried on
  AccountState and shown in the trail for context, not used in the arithmetic.
* `trading_blocked` / `account_blocked` / `trade_suspended_by_user`: any of them blocks.
* `shorting_enabled`: a short setup is blocked when shorting is off.

Symbol-level checks (#59)
-------------------------
When a `MarketStatus` is available (passed to `evaluate`, or produced by
`AccountState.market_status`, which the live engine and the approval re-check set), these
checks run: `symbol_tradable` (asset tradable and active), `not_halted` (no trade for
`halt_stale_seconds` during market hours = suspected halt or LULD pause), and for shorts
`shortable` (asset shortable *and* easy to borrow) and `short_sale_restriction` (SEC Rule
201: after a 10% drop from the prior close, for the rest of that day and the next). The
`earnings_day` check flags (default) or blocks setups on a symbol's earnings date; with no
data it passes with value "unknown". Without a MarketStatus (backtests, replay) these
checks are not run.

If Alpaca rejects an order for margin reasons anyway, the order layer will surface the
rejection; the risk engine is a pre-check, not the final authority.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from collections.abc import Callable
from datetime import datetime
from typing import Any

from .strategies.base import Check, CheckList, Setup


@dataclass
class AccountState:
    equity: float
    buying_power: float
    # Today's P&L. From Alpaca this is equity - last_equity, so it includes unrealized
    # P&L on open positions (stricter than realized only, which is what we want for a
    # loss limit).
    realized_pnl_today: float = 0.0
    open_positions: list[str] = field(default_factory=list)
    pending_proposal_symbols: list[str] = field(default_factory=list)
    # Equity at the previous close; the daily-loss limit is a % of this when known.
    last_equity: float | None = None
    # Intraday margin fields (all optional).
    effective_buying_power: float | None = None
    daytrading_buying_power: float | None = None
    regt_buying_power: float | None = None
    intraday_adjustments: float | None = None
    trading_blocked: bool = False
    shorting_enabled: bool = True
    # Optional symbol -> MarketStatus lookup for the #59 checks (network-backed in live use).
    market_status: Callable[[str], MarketStatus] | None = field(default=None, repr=False, compare=False)

    @property
    def usable_buying_power(self) -> float:
        if self.effective_buying_power is not None:
            return self.effective_buying_power
        return self.buying_power

    @property
    def buying_power_source(self) -> str:
        return "effective_buying_power" if self.effective_buying_power is not None else "buying_power"


@dataclass
class MarketStatus:
    """What the broker/data feed say about one symbol right now. None means unknown."""

    symbol: str
    tradable: bool | None = None  # asset tradable and status active
    shortable: bool | None = None
    easy_to_borrow: bool | None = None
    ssr_active: bool | None = None  # SEC Rule 201 short-sale restriction in force
    ssr_detail: str = ""
    halted: bool | None = None  # suspected halt: no trades for a while during market hours
    halt_detail: str = ""
    earnings_today: bool | None = None
    earnings_detail: str = ""
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class RiskConfig:
    risk_per_trade_pct: float = 0.5
    max_daily_loss_pct: float = 2.0
    max_open_positions: int = 3
    no_entry_minutes_before_close: int = 15
    max_position_pct: float = 25.0
    # When True, pending proposal symbols count toward max_open_positions (an idea the
    # trader may approve is a position we may soon hold). The live engine turns this on.
    count_pending_toward_max_positions: bool = False
    # #59: block shorts while the short-sale restriction applies (False: flag only).
    block_shorts_under_ssr: bool = True
    # #59: "flag" passes the earnings_day check with a note, "block" fails it.
    earnings_day: str = "flag"

    @classmethod
    def from_settings(cls, settings=None) -> RiskConfig:
        if settings is None:
            from .config import get_settings

            settings = get_settings()
        return cls(
            risk_per_trade_pct=settings.account_risk_per_trade_pct,
            max_daily_loss_pct=settings.max_daily_loss_pct,
            max_open_positions=settings.max_open_positions,
            no_entry_minutes_before_close=settings.no_entry_minutes_before_close,
            max_position_pct=settings.max_position_pct,
            block_shorts_under_ssr=settings.risk_block_shorts_under_ssr,
            earnings_day=settings.risk_earnings_day,
        )


@dataclass
class RiskDecision:
    approved: bool
    shares: int
    checks: list[Check]
    sizing: dict[str, Any]

    @property
    def block_reasons(self) -> list[str]:
        return [f"{c.name}: {c.detail}" if c.detail else c.name for c in self.checks if not c.passed]

    def to_dict(self) -> dict:
        return {
            "approved": self.approved,
            "shares": self.shares,
            "checks": [asdict(c) for c in self.checks],
            "sizing": dict(self.sizing),
        }


def _floor_shares(dollars: float, per_share: float) -> int:
    if per_share <= 0 or dollars <= 0:
        return 0
    # tiny epsilon so 100.0 / 1.0 style divisions do not floor to 99 on float noise
    return int(math.floor(dollars / per_share + 1e-9))


def evaluate(
    setup: Setup,
    account: AccountState,
    now: datetime,
    minutes_to_close: float | None,
    config: RiskConfig | None = None,
    market: MarketStatus | None = None,
) -> RiskDecision:
    """Size `setup` and run every account-level check. `minutes_to_close` is None when
    the market is closed. All checks always run, so the trail shows every reason.

    `market` (or, if not given, `account.market_status(symbol)`) enables the symbol-level
    checks; see the module docstring."""
    cfg = config or RiskConfig.from_settings()
    cl = CheckList()
    symbol = setup.symbol.upper()
    if market is None and account.market_status is not None:
        try:
            market = account.market_status(symbol)
        except Exception as e:  # network trouble: record it, the checks below decide
            market = MarketStatus(symbol, errors=[f"market status lookup failed: {type(e).__name__}: {e}"])

    # --- account status ---
    cl.add(
        "account_tradable",
        not account.trading_blocked,
        "blocked" if account.trading_blocked else "ok",
        "not blocked",
        "Alpaca reports trading is blocked on this account" if account.trading_blocked else "",
    )
    if setup.side == "short":
        cl.add(
            "shorting_enabled",
            account.shorting_enabled,
            account.shorting_enabled,
            "True for short setups",
            "" if account.shorting_enabled else "account cannot sell short",
        )

    if market is not None:
        _symbol_checks(cl, setup, market, cfg)

    # --- daily loss limit ---
    base_equity = account.last_equity if account.last_equity else account.equity
    loss_limit = base_equity * cfg.max_daily_loss_pct / 100
    hit = account.realized_pnl_today <= -loss_limit
    cl.add(
        "daily_loss_limit",
        not hit,
        round(account.realized_pnl_today, 2),
        f"> -{loss_limit:.2f} ({cfg.max_daily_loss_pct}% of {base_equity:.2f})",
        "daily loss limit reached, no new entries today" if hit else "",
    )

    # --- open positions ---
    if cfg.count_pending_toward_max_positions:
        held = {s.upper() for s in account.open_positions} | {s.upper() for s in account.pending_proposal_symbols}
        n_open = len(held)
        what = "open positions + pending proposals"
    else:
        n_open = len(account.open_positions)
        what = "open positions"
    cl.add(
        "max_open_positions",
        n_open < cfg.max_open_positions,
        n_open,
        f"< {cfg.max_open_positions}" + (" (incl. pending proposals)" if cfg.count_pending_toward_max_positions else ""),
        "" if n_open < cfg.max_open_positions else f"already at the maximum number of {what}",
    )

    # --- one idea per symbol ---
    open_syms = {s.upper() for s in account.open_positions}
    pending_syms = {s.upper() for s in account.pending_proposal_symbols}
    dup = "open position" if symbol in open_syms else "pending proposal" if symbol in pending_syms else ""
    cl.add(
        "no_existing_exposure",
        not dup,
        dup or "none",
        f"no open position or pending proposal in {symbol}",
        f"already have an {dup} in {symbol}" if dup else "",
    )

    # --- time to close ---
    if minutes_to_close is None:
        cl.add("time_to_close", False, "market closed", f">= {cfg.no_entry_minutes_before_close} min", "market is closed")
    else:
        ok = minutes_to_close >= cfg.no_entry_minutes_before_close
        cl.add(
            "time_to_close",
            ok,
            round(float(minutes_to_close), 1),
            f">= {cfg.no_entry_minutes_before_close} min",
            "" if ok else "too close to the close for a new entry",
        )

    # --- sizing ---
    entry = float(setup.entry)
    rps = float(setup.risk_per_share)
    risk_dollars = account.equity * cfg.risk_per_trade_pct / 100
    raw_shares = _floor_shares(risk_dollars, rps)

    max_position_value = account.equity * cfg.max_position_pct / 100
    cap_value_shares = _floor_shares(max_position_value, entry)

    bp = account.usable_buying_power
    cap_bp_shares = _floor_shares(bp, entry)

    shares = min(raw_shares, cap_value_shares, cap_bp_shares)
    binding = "risk"
    if shares < raw_shares:
        binding = "position_value_cap" if cap_value_shares <= cap_bp_shares else "buying_power"

    cl.add(
        "position_value_cap",
        cap_value_shares >= 1,
        round(max_position_value, 2),
        f"{cfg.max_position_pct}% of equity, >= 1 share at {entry:.2f}",
        f"caps size at {cap_value_shares} shares" if cap_value_shares < raw_shares else "",
    )
    cl.add(
        "buying_power",
        cap_bp_shares >= 1,
        round(bp, 2),
        f">= {entry:.2f} (1 share) [{account.buying_power_source}]",
        f"caps size at {cap_bp_shares} shares" if cap_bp_shares < raw_shares else "",
    )
    cl.add(
        "min_shares",
        shares >= 1,
        shares,
        ">= 1",
        "" if shares >= 1 else ("stop distance is zero" if rps <= 0 else "risk budget too small for one share"),
    )

    sizing = {
        "equity": round(account.equity, 2),
        "risk_pct": cfg.risk_per_trade_pct,
        "risk_dollars": round(risk_dollars, 2),
        "entry": round(entry, 4),
        "stop": round(float(setup.stop), 4),
        "risk_per_share": round(rps, 4),
        "raw_shares": raw_shares,
        "max_position_pct": cfg.max_position_pct,
        "max_position_value": round(max_position_value, 2),
        "position_cap_shares": cap_value_shares,
        "buying_power": round(bp, 2),
        "buying_power_source": account.buying_power_source,
        "buying_power_cap_shares": cap_bp_shares,
        "shares": shares,
        "binding_constraint": binding,
        "position_value": round(shares * entry, 2),
        "dollars_at_risk": round(shares * rps, 2),
        "steps": [
            f"{account.equity:.2f} equity x {cfg.risk_per_trade_pct}% = ${risk_dollars:.2f} risk",
            f"${risk_dollars:.2f} / ${rps:.4f} risk per share = {raw_shares} shares",
            f"position cap {cfg.max_position_pct}% of equity = ${max_position_value:.2f} -> max {cap_value_shares} shares",
            f"buying power ${bp:.2f} ({account.buying_power_source}) -> max {cap_bp_shares} shares",
            f"shares = min({raw_shares}, {cap_value_shares}, {cap_bp_shares}) = {shares} ({binding})",
        ],
        "evaluated_at": now.isoformat(),
    }
    if market is not None:
        sizing["market_status"] = market.to_dict()
    if account.daytrading_buying_power is not None:
        sizing["daytrading_buying_power"] = round(account.daytrading_buying_power, 2)
    if account.intraday_adjustments is not None:
        sizing["intraday_adjustments"] = round(account.intraday_adjustments, 2)

    approved = cl.all_passed
    return RiskDecision(approved=approved, shares=shares if approved else 0, checks=cl.items, sizing=sizing)


def _symbol_checks(cl: CheckList, setup: Setup, m: MarketStatus, cfg: RiskConfig) -> None:
    """#59 checks. Unknown values pass (noted as "unknown"), except shortability, which a
    short must positively confirm."""
    err = "; ".join(m.errors)
    if m.tradable is None:
        cl.add("symbol_tradable", True, "unknown", "tradable and active", err or "asset status unknown")
    else:
        cl.add(
            "symbol_tradable", m.tradable, m.tradable, "tradable and active",
            "" if m.tradable else "Alpaca reports the asset as not tradable (halted, delisted or inactive)",
        )  # fmt: skip
    if m.halted is None:
        cl.add("not_halted", True, "unknown", "trading recently", m.halt_detail or err or "halt status unknown")
    else:
        cl.add("not_halted", not m.halted, "halted" if m.halted else "trading", "trading recently", m.halt_detail)
    if setup.side == "short":
        ok = bool(m.shortable) and bool(m.easy_to_borrow)
        if m.shortable is None or m.easy_to_borrow is None:
            detail = err or "could not confirm the asset is shortable and easy to borrow"
        elif not m.shortable:
            detail = "asset is not shortable at Alpaca"
        elif not m.easy_to_borrow:
            detail = "asset is hard to borrow"
        else:
            detail = ""
        value = "unknown" if m.shortable is None else f"shortable={m.shortable}, easy_to_borrow={m.easy_to_borrow}"
        cl.add("shortable", ok, value, "shortable and easy_to_borrow", detail)
        if m.ssr_active is None:
            cl.add("short_sale_restriction", True, "unknown", "not in force", m.ssr_detail or err or "could not check SSR")
        elif m.ssr_active:
            block = cfg.block_shorts_under_ssr
            cl.add(
                "short_sale_restriction", not block, "in force", "not in force",
                (m.ssr_detail or "SEC Rule 201 in force") + ("" if block else " (flag only: shorts fill on upticks only)"),
            )  # fmt: skip
        else:
            cl.add("short_sale_restriction", True, "not in force", "not in force", m.ssr_detail)
    block_earn = cfg.earnings_day == "block"
    if m.earnings_today is None:
        cl.add("earnings_day", True, "unknown", "not an earnings day", m.earnings_detail or "no earnings data for symbol")
    elif m.earnings_today:
        cl.add(
            "earnings_day", not block_earn, "earnings day", "not an earnings day",
            (m.earnings_detail or "earnings today") + ("" if block_earn else " (flag only)"),
        )  # fmt: skip
    else:
        cl.add("earnings_day", True, "no", "not an earnings day", m.earnings_detail)


# ---------------------------------------------------------------------------
# Alpaca adapter (network)
# ---------------------------------------------------------------------------


def _f(v) -> float | None:
    if v is None or v == "":
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def account_state_from_alpaca(pending_proposal_symbols: list[str] | None = None, client=None) -> AccountState:
    """Read-only snapshot of the paper account. `client` is injectable for tests."""
    if client is None:
        from .broker import get_trading_client

        client = get_trading_client()
    acct = client.get_account()
    positions = client.get_all_positions()

    equity = _f(acct.equity) or 0.0
    last_equity = _f(getattr(acct, "last_equity", None))
    blocked = any(
        bool(getattr(acct, k, False)) for k in ("trading_blocked", "account_blocked", "trade_suspended_by_user")
    )
    return AccountState(
        equity=equity,
        buying_power=_f(acct.buying_power) or 0.0,
        realized_pnl_today=(equity - last_equity) if last_equity else 0.0,
        open_positions=[p.symbol for p in positions],
        pending_proposal_symbols=list(pending_proposal_symbols or []),
        last_equity=last_equity,
        effective_buying_power=_f(getattr(acct, "effective_buying_power", None)),
        daytrading_buying_power=_f(getattr(acct, "daytrading_buying_power", None)),
        regt_buying_power=_f(getattr(acct, "regt_buying_power", None)),
        intraday_adjustments=_f(getattr(acct, "intraday_adjustments", None)),
        trading_blocked=blocked,
        shorting_enabled=bool(getattr(acct, "shorting_enabled", True)),
    )
