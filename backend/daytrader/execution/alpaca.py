"""Paper bracket orders on Alpaca (#28). PAPER ONLY.

The client always comes from `broker.get_trading_client()` (paper=True, live keys refused),
and `broker.assert_paper_client()` is checked again right before every call that writes to
the broker. There is no code path here that can reach a real-money account.

    submit(proposal_id)   APPROVED -> SUBMITTED: one bracket order (entry, stop-loss leg,
                          take-profit leg). Used as the API's `on_approved` hook.
    sync()                polls Alpaca and maps order updates onto the proposal:
                          entry filled -> FILLED; entry cancelled/expired/rejected with
                          nothing filled -> CANCELLED; a leg (or a manual close) filled ->
                          CLOSED with realized P&L. Entries unfilled after
                          `entry_timeout_minutes` are cancelled.

Idempotency: one approval = one order. `submit` only acts on an APPROVED proposal with no
order row, under a lock; the client_order_id is deterministic per proposal
(`dt-<id>-<created_at>`), so a retry after a crash finds the order Alpaca already has
instead of sending a second one, and Alpaca itself rejects a duplicate client_order_id.
"""

from __future__ import annotations

import logging
import re
import threading
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from .. import proposals as P
from ..broker import LiveTradingRefused, assert_paper_client
from ..proposals.models import Order, Proposal

log = logging.getLogger("daytrader.execution")

S = P.ProposalStatus
OPEN_STATUSES = {
    "new", "accepted", "pending_new", "partially_filled", "accepted_for_bidding", "held", "calculated",
    "pending_review", "pending_replace", "pending_cancel", "replaced", "stopped", "suspended",
}  # fmt: skip
DEAD_STATUSES = {"canceled", "expired", "rejected", "done_for_day"}


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _v(x: Any) -> Any:
    return getattr(x, "value", x)


def _status(o: Any) -> str:
    return str(_v(getattr(o, "status", "")) or "").lower()


def _f(x: Any) -> float | None:
    try:
        return None if x is None or x == "" else float(x)
    except (TypeError, ValueError):
        return None


def _dt(x: Any) -> datetime | None:
    if x is None:
        return None
    if isinstance(x, datetime):
        return x if x.tzinfo else x.replace(tzinfo=timezone.utc)
    try:
        d = datetime.fromisoformat(str(x).replace("Z", "+00:00"))
        return d if d.tzinfo else d.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def px(x: float) -> float:
    """Alpaca accepts 2 decimals at or above $1, 4 below."""
    return round(float(x), 2 if x >= 1 else 4)


def client_order_id(p: Proposal) -> str:
    return f"dt-{p.id}-{p.created_at:%Y%m%d%H%M%S}"


EOD_SUFFIX = "-eod"
COID_RE = re.compile(r"^dt-(\d+)-(\d{14})(-eod)?$")


def eod_client_order_id(p: Proposal) -> str:
    """The end-of-day flatten exit order (#33): one per proposal, so a retry finds it."""
    return client_order_id(p) + EOD_SUFFIX


def is_eod_order(o: Any) -> bool:
    return str(getattr(o, "client_order_id", "") or "").endswith(EOD_SUFFIX)


def owner_of(s: Session, o: Any) -> Proposal | None:
    """The proposal that created broker order `o` (an entry, or a flatten exit), or None
    if dayTrader did not create it. Matched by the full client_order_id (`dt-<id>-<created>`,
    so a recreated database cannot claim an old order) or by the stored broker order id."""
    m = COID_RE.match(str(getattr(o, "client_order_id", "") or ""))
    if m:
        p = s.get(Proposal, int(m.group(1)))
        if p is not None and client_order_id(p) == f"dt-{m.group(1)}-{m.group(2)}":
            return p
    oid = str(getattr(o, "id", "") or "")
    if oid:
        row = s.scalars(select(Order).where(Order.broker_order_id == oid)).first()
        if row is not None:
            return row.proposal
    return None


def exit_reason(o: Any) -> str:
    return "eod_flatten" if is_eod_order(o) else "manual"


def _publish(p: Proposal) -> None:
    try:
        from ..api.events import publish_proposal

        publish_proposal(p)
    except Exception:
        log.debug("publish failed", exc_info=True)


class PaperExecutor:
    def __init__(
        self,
        session_factory: sessionmaker[Session],
        client_factory: Callable[[], Any] | None = None,
        *,
        entry_type: str = "limit",
        time_in_force: str = "day",
        entry_timeout_minutes: float = 15,
        clock: Callable[[], datetime] = utcnow,
    ) -> None:
        if entry_type not in ("limit", "market"):
            raise ValueError(f"entry_type must be limit or market, not {entry_type!r}")
        if time_in_force not in ("day", "gtc"):
            raise ValueError(f"bracket orders need time_in_force day or gtc, not {time_in_force!r}")
        self.sf = session_factory
        self.client_factory = client_factory
        self.entry_type = entry_type
        self.time_in_force = time_in_force
        self.entry_timeout = timedelta(minutes=entry_timeout_minutes)
        self.clock = clock
        self._lock = threading.Lock()
        self._cancel_sent: set[str] = set()

    @classmethod
    def from_settings(cls, session_factory, settings=None, client_factory=None) -> PaperExecutor:
        from ..config import get_settings

        s = settings or get_settings()
        return cls(
            session_factory,
            client_factory,
            entry_type=s.execution_entry_type,
            time_in_force=s.execution_time_in_force,
            entry_timeout_minutes=s.execution_entry_timeout_minutes,
        )

    # ------------------------------------------------------------------ client

    def client(self):
        """The paper trading client. Raises LiveTradingRefused unless it is a paper client."""
        if self.client_factory is not None:
            c = self.client_factory()
        else:
            from ..broker import get_trading_client

            c = get_trading_client()
        assert_paper_client(c)
        return c

    # ------------------------------------------------------------------ submit

    def build_request(self, p: Proposal):
        from alpaca.trading.enums import OrderClass, OrderSide, TimeInForce
        from alpaca.trading.requests import LimitOrderRequest, MarketOrderRequest, StopLossRequest, TakeProfitRequest

        common = dict(
            symbol=p.symbol,
            qty=int(p.shares),
            side=OrderSide.BUY if p.side == "long" else OrderSide.SELL,
            time_in_force=TimeInForce(self.time_in_force),
            order_class=OrderClass.BRACKET,
            client_order_id=client_order_id(p),
            take_profit=TakeProfitRequest(limit_price=px(p.target)),
            stop_loss=StopLossRequest(stop_price=px(p.stop)),
        )
        if self.entry_type == "market":
            return MarketOrderRequest(**common)
        return LimitOrderRequest(limit_price=px(p.entry), **common)

    @staticmethod
    def _find(client, coid: str):
        try:
            return client.get_order_by_client_id(coid)
        except Exception:
            return None

    def submit(self, proposal_id: int) -> str | None:
        """Send the bracket order for an APPROVED proposal. Returns the broker order id,
        or None if nothing was sent (not APPROVED, already has an order, or refused)."""
        with self._lock, self.sf() as s:
            p = P.get(proposal_id, session=s)
            if p.status != S.APPROVED.value or p.orders:
                log.info("event=submit_skipped proposal_id=%s status=%s orders=%d", p.id, p.status, len(p.orders))
                return None
            try:
                client = self.client()
            except (LiveTradingRefused, RuntimeError) as e:
                return self._give_up(s, p, f"not submitted: {e}")
            coid = client_order_id(p)
            order = self._find(client, coid)
            if order is None:
                try:
                    assert_paper_client(client)
                    order = client.submit_order(self.build_request(p))
                except LiveTradingRefused as e:
                    return self._give_up(s, p, f"not submitted: {e}")
                except Exception as e:
                    order = self._find(client, coid)  # the request may have gone through
                    if order is None:
                        log.warning("event=order_rejected proposal_id=%s error=%s", p.id, e)
                        return self._give_up(s, p, f"broker rejected the order: {e}")
            elif str(getattr(order, "symbol", p.symbol)).upper() != p.symbol:
                return self._give_up(s, p, f"client_order_id {coid} already used for {order.symbol}")
            oid = str(order.id)
            P.mark_submitted(p.id, oid, now=self.clock(), session=s)
            s.commit()
            s.refresh(p)
            _publish(p)
            log.info("event=order_submitted proposal_id=%s order_id=%s coid=%s", p.id, oid, coid)
            return oid

    def _give_up(self, s: Session, p: Proposal, reason: str) -> None:
        P.cancel(p.id, "system", reason, now=self.clock(), session=s)
        s.commit()
        s.refresh(p)
        _publish(p)
        return None

    # ------------------------------------------------------------------ sync

    def sync(self) -> int:
        """One poll of every SUBMITTED/FILLED proposal. Returns the number of state changes."""
        with self.sf() as s:
            ids = s.scalars(
                select(Proposal.id).where(Proposal.status.in_([S.SUBMITTED.value, S.FILLED.value])).order_by(Proposal.id)
            ).all()
        if not ids:
            return 0
        client = self.client()
        changes = 0
        for pid in ids:
            with self.sf() as s:
                try:
                    changes += self._sync_one(s, client, pid)
                    s.commit()
                except Exception:
                    s.rollback()
                    log.exception("event=sync_failed proposal_id=%s", pid)
        return changes

    def _sync_one(self, s: Session, client, pid: int) -> int:
        from alpaca.trading.requests import GetOrderByIdRequest

        p = P.get(pid, session=s)
        o = p.order
        if o is None or not o.broker_order_id:
            return 0
        bo = client.get_order_by_id(o.broker_order_id, filter=GetOrderByIdRequest(nested=True))
        changes = 0
        if p.status == S.SUBMITTED.value:
            st = _status(bo)
            filled_qty = _f(getattr(bo, "filled_qty", None)) or 0.0
            price = _f(getattr(bo, "filled_avg_price", None))
            if price is not None and (st == "filled" or (st in DEAD_STATUSES and filled_qty > 0)):
                P.mark_filled(
                    p.id, price, int(filled_qty) or None,
                    filled_at=_dt(getattr(bo, "filled_at", None)) or self.clock(), session=s,
                )  # fmt: skip
                changes += 1
            elif st in DEAD_STATUSES and filled_qty == 0:
                P.cancel(p.id, "broker", f"entry order {st} at the broker before any fill", now=self.clock(), session=s)
                self._publish_after(s, p)
                return 1
            else:
                self._maybe_timeout(client, p, bo, st)
                return 0
        if p.status == S.FILLED.value:
            changes += self._maybe_close(s, client, p, bo)
        if changes:
            self._publish_after(s, p)
        return changes

    def _publish_after(self, s: Session, p: Proposal) -> None:
        s.flush()
        s.refresh(p)
        _publish(p)

    def _maybe_timeout(self, client, p: Proposal, bo, st: str) -> None:
        sent = p.order.submitted_at if p.order else None
        if sent is None or self.clock() - sent < self.entry_timeout:
            return
        oid = str(bo.id)
        if oid in self._cancel_sent or st == "pending_cancel" or st not in OPEN_STATUSES:
            return
        assert_paper_client(client)
        client.cancel_order_by_id(oid)
        self._cancel_sent.add(oid)
        log.info("event=entry_timeout_cancel proposal_id=%s order_id=%s status=%s", p.id, oid, st)

    def _maybe_close(self, s: Session, client, p: Proposal, bo) -> int:
        legs = list(getattr(bo, "legs", None) or [])
        for leg in legs:
            if _status(leg) == "filled":
                kind = str(_v(getattr(leg, "type", None) or getattr(leg, "order_type", "")) or "").lower()
                reason = "target" if kind == "limit" else "stop"
                price = _f(leg.filled_avg_price)
                if price is None:
                    continue
                P.close(p.id, price, reason, closed_at=_dt(getattr(leg, "filled_at", None)) or self.clock(), session=s)
                return 1
        if legs and all(_status(leg) in DEAD_STATUSES for leg in legs):
            exit_order = self._manual_exit(client, p, bo, {str(leg.id) for leg in legs})
            if exit_order is not None:
                P.close(
                    p.id, _f(exit_order.filled_avg_price), exit_reason(exit_order),
                    closed_at=_dt(getattr(exit_order, "filled_at", None)) or self.clock(), session=s,
                )  # fmt: skip
                return 1
        return 0

    def _manual_exit(self, client, p: Proposal, bo, leg_ids: set[str]):
        """The filled order that flattened the position after both legs were cancelled
        (the end-of-day flatten, or e.g. the dashboard's close button). None if there is none yet."""
        from alpaca.trading.enums import QueryOrderStatus
        from alpaca.trading.requests import GetOrdersRequest

        eod = self._find(client, eod_client_order_id(p))
        if eod is not None and _status(eod) == "filled" and _f(getattr(eod, "filled_avg_price", None)) is not None:
            return eod

        filled_at = p.order.filled_at if p.order else None
        req = GetOrdersRequest(status=QueryOrderStatus.CLOSED, symbols=[p.symbol], after=filled_at, limit=50)
        exit_side = "sell" if p.side == "long" else "buy"
        for o in client.get_orders(filter=req) or []:
            if str(o.id) == str(bo.id) or str(o.id) in leg_ids:
                continue
            if str(_v(o.side)).lower() == exit_side and _status(o) == "filled" and _f(o.filled_avg_price) is not None:
                return o
        return None


class HaltWatcher:
    """Expires PROPOSED proposals whose symbol stops trading (#59): asset not tradable, or
    no trade for `halt_stale_seconds` while the market is open."""

    def __init__(self, session_factory: sessionmaker[Session], market_status, clock=utcnow) -> None:
        self.sf = session_factory
        self.market_status = market_status
        self.clock = clock

    def tick(self) -> list[int]:
        now = self.clock()
        with self.sf() as s:
            pending = P.list_pending(now, session=s)
            if not pending:
                return []
            done = []
            cache: dict[str, Any] = {}
            for p in pending:
                if p.symbol not in cache:
                    try:
                        cache[p.symbol] = self.market_status(p.symbol)
                    except Exception:
                        log.exception("market status for %s failed", p.symbol)
                        cache[p.symbol] = None
                m = cache[p.symbol]
                if m is None:
                    continue
                why = None
                if m.tradable is False:
                    why = "halt: Alpaca reports the asset as not tradable"
                elif m.halted:
                    why = f"halt: {m.halt_detail}"
                if why is None:
                    continue
                try:
                    P.expire(p.id, why, actor="system", now=now, session=s)
                    s.commit()
                    s.refresh(p)
                    _publish(p)
                    done.append(p.id)
                    log.info("event=expired proposal_id=%s symbol=%s reason=%r", p.id, p.symbol, why)
                except P.IllegalTransition:
                    s.rollback()
            return done
