"""The proposal engine: one closed 1-minute bar in, zero or more stored decisions out.

For every closed bar of a symbol the engine re-prepares that symbol's indicators, asks
each strategy whether a setup fires *at that bar*, and runs every setup through the
gates, in order:

    1. strategy   the strategy is enabled_for_live (EngineConfig.enabled_for_live)
    2. model      model score >= threshold, if a model is configured
    3. risk       risk.evaluate (pending proposals count toward max positions and
                  block a second idea in the same symbol; no entries in the last
                  `no_entry_minutes_before_close` minutes)
    4. budget     fewer than k proposals already made this session

Every setup is stored, whatever happens, with the outcome of every gate in
trail["gates"] (same shape as the strategy checks). If all gates pass it becomes a
PROPOSED proposal; otherwise it is stored as SHADOW with trail["shadow_reason"] naming
the first failing gate as "<code>: <detail>", code one of strategy_disabled,
model_unavailable, model_below_threshold, risk_blocked, account_unavailable,
budget_exhausted. "No proposals today" is the normal outcome while no strategy has
a demonstrated edge: every signal is then a SHADOW row, for research.

One signal per strategy/symbol/side/session (same rule as Strategy.scan), enforced
against the database so a restart does not re-signal. Pending proposals are expired
when their TTL passes or when price runs away from the plan.

The engine never places orders and never builds a broker client; the live account
snapshot comes in through `account` (a callable), so replay can use a stub.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import date, datetime, time, timedelta, timezone
from typing import Any

import pandas as pd

from .. import proposals as P
from ..indicators import prepare
from ..risk import AccountState, RiskDecision, evaluate
from ..strategies import Strategy, default_strategies
from ..strategies.base import Check, Setup
from .config import EngineConfig

log = logging.getLogger("daytrader.engine")

NY = "America/New_York"
REGULAR_CLOSE = time(16, 0)
MARKET_SYMBOL = "SPY"

AccountProvider = Callable[[list[str]], AccountState]
Clock = Callable[[], datetime]


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def session_bounds(day: date) -> tuple[datetime, datetime]:
    """[midnight, next midnight) New York time for `day`, as aware datetimes."""
    start = pd.Timestamp(day, tz=NY)
    return start.to_pydatetime(), (start + pd.Timedelta(days=1)).to_pydatetime()


@dataclass
class Decision:
    setup: Setup
    status: str  # PROPOSED or SHADOW
    reason: str | None
    proposal_id: int
    shares: int
    gates: list[Check] = field(default_factory=list)
    score: float | None = None

    def line(self) -> str:
        s = self.setup
        txt = (
            f"{s.timestamp:%H:%M} {s.symbol:<5} {s.strategy:<15} {s.side:<5} "
            f"entry {s.entry:.2f} stop {s.stop:.2f} target {s.target:.2f} shares {self.shares} -> {self.status}"
        )
        return txt + (f" ({self.reason})" if self.reason else "")


def publish(p) -> None:
    """Push a created/changed row to dashboard websocket clients (if the API is in this
    process; otherwise its DB poller picks the change up). Never fails the engine."""
    try:
        from ..api.events import publish_proposal

        publish_proposal(p, reason="state")
    except Exception:
        log.debug("publish failed", exc_info=True)


def load_scorer(version: str | None):
    """(scorer, None) or (None, why-not)."""
    if version is None:
        return None, "model gate disabled"
    try:
        from ..ml.model import Scorer

        return Scorer.load(None if version == "latest" else version), None
    except Exception as e:  # no trained model, unreadable files, lightgbm problems
        return None, f"{type(e).__name__}: {e}"


class Engine:
    def __init__(
        self,
        config: EngineConfig | None = None,
        *,
        account: AccountProvider,
        strategies: list[Strategy] | None = None,
        clock: Clock = utcnow,
        closes: dict[date, time] | None = None,
        scorer: Any = None,
        mode: str = "live",
    ) -> None:
        cfg = config or EngineConfig.from_settings()
        # pending proposals are ideas we may soon hold: count them toward max positions
        self.config = replace(cfg, risk=replace(cfg.risk, count_pending_toward_max_positions=True))
        self.account = account
        self.strategies = strategies if strategies is not None else default_strategies()
        self.clock = clock
        self.closes: dict[date, time] = dict(closes or {})
        self.mode = mode
        if scorer is None and self.config.model is not None:
            scorer, self.model_error = load_scorer(self.config.model)
        else:
            self.model_error = None
        self.scorer = scorer
        self.prepared: dict[str, pd.DataFrame] = {}
        self.decisions: list[Decision] = []
        self._seen: set[tuple] = set()
        self._last_expire: datetime | None = None

    # ------------------------------------------------------------------ bar handling

    def on_bar(self, symbol: str, frame: pd.DataFrame) -> list[Decision]:
        """Listener for LiveBarFeed / ReplayBarFeed: `frame` holds history plus today's
        bars up to and including the bar that just closed (its last row)."""
        now = self.clock()
        self.expire_due(now)
        if frame is None or len(frame) < 2:
            return []
        symbol = symbol.upper()
        df = prepare(frame, closes=self.closes or None)
        self.prepared[symbol] = df
        self._expire_drifted(symbol, float(df["close"].iloc[-1]), now)
        i = len(df) - 1
        out: list[Decision] = []
        for strat in self.strategies:
            try:
                setup = strat.evaluate(df, i, symbol)
            except Exception:
                log.exception("strategy=%s symbol=%s evaluate failed", strat.name, symbol)
                continue
            if setup is None or not self._first_signal(setup):
                continue
            out.append(self.decide(setup, df, now))
        return out

    def expire_due(self, now: datetime, force: bool = False) -> list[int]:
        """Periodic TTL expiry (at most every `expire_every_seconds` of engine time)."""
        last = self._last_expire
        if not force and last is not None and (now - last).total_seconds() < self.config.expire_every_seconds:
            return []
        self._last_expire = now
        ids = P.expire_stale(now)
        for pid in ids:
            log.info("event=expired proposal_id=%s reason=ttl", pid)
            publish(P.get(pid))
        return ids

    def _expire_drifted(self, symbol: str, price: float, now: datetime) -> None:
        k = self.config.max_drift_r
        if k <= 0:
            return
        for p in P.list_pending_for(symbol):
            risk = abs(p.entry - p.stop)
            through_stop = price <= p.stop if p.side == "long" else price >= p.stop
            moved = abs(price - p.entry) / risk if risk > 0 else 0.0
            if through_stop:
                why = f"price {price:.2f} traded through the stop {p.stop:.2f}"
            elif moved >= k:
                why = f"price {price:.2f} moved {moved:.2f}R from entry {p.entry:.2f} (limit {k}R)"
            else:
                continue
            try:
                P.expire(p.id, why, now=now)
                publish(P.get(p.id))
                log.info("event=expired proposal_id=%s symbol=%s reason=%r", p.id, symbol, why)
            except P.IllegalTransition:
                pass  # decided concurrently

    def _first_signal(self, setup: Setup) -> bool:
        day = setup.timestamp.date()
        key = (day, setup.strategy, setup.symbol.upper(), setup.side)
        if key in self._seen:
            return False
        self._seen.add(key)
        start, end = session_bounds(day)
        existing = P.list_between(start, end, symbol=setup.symbol, strategy=setup.strategy, side=setup.side)
        return not existing

    # ------------------------------------------------------------------ gates

    def minutes_to_close(self, day: date, now: datetime) -> float | None:
        close_t = self.closes.get(day, REGULAR_CLOSE)
        close_dt = pd.Timestamp.combine(day, close_t).tz_localize(NY)
        mins = (close_dt - pd.Timestamp(now)).total_seconds() / 60
        return mins if mins > 0 else None

    def _model_gate(self, setup: Setup, df: pd.DataFrame) -> tuple[Check, Any]:
        if self.config.model is None:
            return Check("model", True, None, "disabled", "model gate disabled by config; score None"), None
        if self.scorer is None:
            return Check("model", False, None, "a trained model", f"no model loaded ({self.model_error})"), None
        from ..ml.features import add_context_columns, market_frame, setup_features

        ctx = add_context_columns(df.copy())
        spy = self.prepared.get(MARKET_SYMBOL)
        market = market_frame(spy) if spy is not None else None
        res = self.scorer.score_features(setup_features(setup, ctx, market))
        thr = self.config.min_score if self.config.min_score is not None else res.threshold
        ok = res.expected_r >= thr
        return (
            Check("model", ok, res.expected_r, f">= {thr} {res.score_label}", f"model {res.model_version}"),
            res,
        )

    def _risk_gate(self, setup: Setup, now: datetime) -> tuple[Check, RiskDecision | None, AccountState | None]:
        pending = P.active_symbols()
        try:
            acct = self.account(pending)
        except Exception as e:
            log.exception("account snapshot failed")
            return Check("risk", False, None, "all risk checks pass", f"account snapshot failed ({e})"), None, None
        acct.pending_proposal_symbols = sorted(set(acct.pending_proposal_symbols) | set(pending))
        dec = evaluate(setup, acct, now, self.minutes_to_close(setup.timestamp.date(), now), self.config.risk)
        detail = "; ".join(dec.block_reasons) if not dec.approved else f"{dec.shares} shares"
        return Check("risk", dec.approved, dec.sizing.get("shares"), "all risk checks pass", detail), dec, acct

    def _budget_gate(self, setup: Setup) -> Check:
        start, end = session_bounds(setup.timestamp.date())
        n = len(P.list_between(start, end, include_shadow=False))
        k = self.config.daily_budget
        return Check(
            "daily_budget", n < k, n, f"< {k} proposals this session",
            "" if n < k else "daily budget used up: no more proposals today",
        )

    def _reason_code(self, failed: Check, ml: Any, acct: AccountState | None) -> str:
        if failed.name == "strategy":
            return "strategy_disabled"
        if failed.name == "model":
            return "model_unavailable" if ml is None else "model_below_threshold"
        if failed.name == "risk":
            return "account_unavailable" if acct is None else "risk_blocked"
        return "budget_exhausted"

    def decide(self, setup: Setup, df: pd.DataFrame, now: datetime) -> Decision:
        enabled = self.config.enabled(setup.strategy)
        gates = [
            Check(
                "strategy", enabled, "enabled" if enabled else "shadow", "enabled_for_live",
                "" if enabled else "not enabled for live: no demonstrated net edge, shadow mode only",
            )
        ]
        model_check, ml = self._model_gate(setup, df)
        gates.append(model_check)
        risk_check, risk_dec, acct = self._risk_gate(setup, now)
        gates.append(risk_check)
        gates.append(self._budget_gate(setup))

        failed = next((g for g in gates if not g.passed), None)
        extra = {
            "gates": gates,
            "engine": {
                "mode": self.mode,
                "bar_time": setup.timestamp.isoformat(),
                "decided_at": now.isoformat(),
                "config": self.config.summary(),
                "account": None if acct is None else {
                    "equity": acct.equity,
                    "buying_power": acct.usable_buying_power,
                    "open_positions": acct.open_positions,
                    "pending_proposal_symbols": acct.pending_proposal_symbols,
                },
            },
        }
        if failed is None:
            assert risk_dec is not None
            p = P.create_from_setup(
                setup, risk_dec, ml=ml, ttl_minutes=self.config.proposal_ttl_minutes, now=now, extra_trail=extra
            )
            status, reason, shares = P.ProposalStatus.PROPOSED.value, None, p.shares
        else:
            reason = f"{self._reason_code(failed, ml, acct)}: {failed.detail}"
            p = P.create_shadow(setup, reason, risk_dec, ml=ml, now=now, extra_trail=extra)
            status, shares = P.ProposalStatus.SHADOW.value, p.shares
        publish(P.get(p.id))
        d = Decision(setup, status, reason, p.id, shares, gates, None if ml is None else ml.score)
        self.decisions.append(d)
        log.info(
            "event=decision proposal_id=%s symbol=%s strategy=%s side=%s bar=%s status=%s shares=%s score=%s reason=%r",
            p.id, setup.symbol, setup.strategy, setup.side, setup.timestamp.isoformat(), status, shares,
            d.score, reason,
        )
        return d
