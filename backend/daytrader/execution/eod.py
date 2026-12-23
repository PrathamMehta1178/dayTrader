"""End-of-day flatten (#33). PAPER ONLY.

Every strategy is intraday and the bracket legs are `day` orders, so a position still open
at the close would sit overnight with no stop. From `minutes_before_close` (default 5:
15:55 ET, 12:55 on a 13:00 half day) until the close, every tick:

    APPROVED   (no order yet)        -> CANCELLED ("eod_flatten: ...")
    SUBMITTED  entry order open      -> entry cancelled; the order sync then records
                                        CANCELLED (or FILLED for a partial fill, which the
                                        next tick closes)
    FILLED     bracket legs open     -> legs cancelled; once they are dead, one market order
                                        for the filled quantity (capped at the broker
                                        position) with client_order_id `<entry coid>-eod`;
                                        when it fills -> CLOSED, reason "eod_flatten"
    any other open order dayTrader created (by client_order_id) -> cancelled

Times come from Alpaca's market clock (`next_close`), so early closes need no calendar of
their own. Only orders and positions dayTrader created are touched: everything else is
listed under `left_alone` in the status (and on the dashboard), never changed.

Idempotent and restart-safe: each tick re-derives what to do from the database and the
broker, the exit order's client_order_id is deterministic (a retry finds it instead of
sending a second one), and a server started after the flatten time flattens on its first
tick if the market is still open. Anything not flat `alert_minutes_before_close` before the
close, and any exit the broker refuses, raises an alert (email, once per key).

`broker.assert_paper_client()` is checked right before every cancel and submit.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from .. import proposals as P
from ..broker import LiveTradingRefused, assert_paper_client
from ..proposals.models import Proposal
from .alpaca import (
    DEAD_STATUSES,
    OPEN_STATUSES,
    PaperExecutor,
    _dt,
    _f,
    _publish,
    _status,
    _v,
    eod_client_order_id,
    is_eod_order,
    owner_of,
    utcnow,
)

log = logging.getLogger("daytrader.execution.eod")

NY = ZoneInfo("America/New_York")
S = P.ProposalStatus
WORKING = (S.APPROVED.value, S.SUBMITTED.value, S.FILLED.value)
MAX_LOG = 100

AlertFn = Callable[[str, str, list[str]], Any]  # (key, subject, lines)


@dataclass
class MarketClock:
    is_open: bool
    next_open: datetime | None
    next_close: datetime | None  # while open: today's close (early on a half day)


def market_clock(client) -> MarketClock:
    c = client.get_clock()
    return MarketClock(bool(getattr(c, "is_open", False)), _dt(getattr(c, "next_open", None)), _dt(getattr(c, "next_close", None)))


def _iso(d: datetime | None) -> str | None:
    return d.isoformat() if d else None


def _qty(x: Any) -> float:
    return _f(x) or 0.0


def signed_positions(positions) -> dict[str, float]:
    """symbol -> signed quantity (short < 0). Alpaca reports shorts with side=short and,
    depending on the endpoint version, a negative or positive qty."""
    out: dict[str, float] = {}
    for pos in positions or []:
        q = abs(_qty(getattr(pos, "qty", 0)))
        side = str(_v(getattr(pos, "side", "")) or "").lower()
        if side == "short" or _qty(getattr(pos, "qty", 0)) < 0:
            q = -q
        sym = str(getattr(pos, "symbol", "")).upper()
        out[sym] = out.get(sym, 0.0) + q
    return out


def order_summary(o: Any) -> dict[str, Any]:
    return {
        "id": str(getattr(o, "id", "")),
        "client_order_id": getattr(o, "client_order_id", None),
        "symbol": getattr(o, "symbol", None),
        "side": str(_v(getattr(o, "side", "")) or "") or None,
        "type": str(_v(getattr(o, "type", None) or getattr(o, "order_type", "")) or "") or None,
        "status": _status(o) or None,
        "qty": _f(getattr(o, "qty", None)),
    }


def _open_parts(o: Any) -> list[Any]:
    """The order and its bracket legs that are still working (cancel-able)."""
    return [x for x in [o, *(getattr(o, "legs", None) or [])] if _status(x) in OPEN_STATUSES and _status(x) != "pending_cancel"]


class Flattener:
    def __init__(
        self,
        session_factory: sessionmaker[Session],
        executor: PaperExecutor,
        *,
        minutes_before_close: float = 5,
        cutoff_minutes_before_close: float = 10,
        alert_minutes_before_close: float = 1,
        alert: AlertFn | None = None,
        clock: Callable[[], datetime] = utcnow,
        enabled: bool = True,
    ) -> None:
        self.sf = session_factory
        self.ex = executor
        self.minutes = float(minutes_before_close)
        self.cutoff_minutes = float(cutoff_minutes_before_close)
        self.alert_minutes = float(alert_minutes_before_close)
        self.alert_fn = alert
        self.clock = clock
        self.enabled = enabled
        self._day: date | None = None
        self._actions: list[dict] = []
        self._errors: list[dict] = []
        self._alerted: set[str] = set()
        self._cancelled: set[str] = set()  # order ids cancelled during the current tick
        self.status: dict[str, Any] = self._base_status("starting")

    @classmethod
    def from_settings(cls, session_factory, executor, settings=None, alert: AlertFn | None = None) -> Flattener:
        from ..config import get_settings

        s = settings or get_settings()
        return cls(
            session_factory, executor,
            minutes_before_close=s.eod_flatten_minutes_before_close,
            cutoff_minutes_before_close=s.eod_approval_cutoff_minutes_before_close,
            alert=alert, enabled=s.eod_flatten_enabled,
        )  # fmt: skip

    # ------------------------------------------------------------------ status

    def _base_status(self, state: str) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "state": state,  # disabled | starting | unknown | closed | waiting | flattening | flat
            "minutes_before_close": self.minutes,
            "cutoff_minutes_before_close": self.cutoff_minutes,
            "market_open": None,
            "close_at": None,
            "flatten_at": None,
            "cutoff_at": None,
            "last_run_at": None,
            "error": None,
            "remaining": [],
            "left_alone": [],
            "actions": list(self._actions),
            "errors": list(self._errors),
        }

    def times(self, mc: MarketClock) -> tuple[datetime | None, datetime | None, datetime | None]:
        """(close, flatten, approval cutoff) for the current or next session."""
        close = mc.next_close
        if close is None:
            return None, None, None
        return close, close - timedelta(minutes=self.minutes), close - timedelta(minutes=self.cutoff_minutes)

    def _roll(self, now: datetime) -> None:
        d = now.astimezone(NY).date()
        if d != self._day:
            self._day = d
            self._actions, self._errors = [], []
            self._alerted = {k for k in self._alerted if k.startswith(d.isoformat())}

    def _act(self, pid: int | None, symbol: str | None, action: str, detail: str, s: Session | None = None) -> None:
        rec = {"at": self.clock().isoformat(), "proposal_id": pid, "symbol": symbol, "action": action, "detail": detail}
        self._actions = [*self._actions, rec][-MAX_LOG:]
        log.info("event=eod_flatten action=%s proposal_id=%s symbol=%s detail=%r", action, pid, symbol, detail)
        if pid is not None and s is not None:
            try:
                P.record_check(pid, "eod_flatten", rec, actor="system", note=f"eod_flatten: {detail}", now=self.clock(), session=s)
                s.commit()
            except Exception:
                s.rollback()
                log.exception("could not record the flatten step on proposal %s", pid)

    def _error(self, pid: int | None, symbol: str | None, message: str, alert: bool = True) -> None:
        rec = {"at": self.clock().isoformat(), "proposal_id": pid, "symbol": symbol, "message": message}
        # a retry that fails the same way updates the entry instead of adding one per tick
        rest = [e for e in self._errors if (e["proposal_id"], e["symbol"], e["message"]) != (pid, symbol, message)]
        self._errors = [*rest, rec][-MAX_LOG:]
        log.warning("event=eod_flatten_error proposal_id=%s symbol=%s message=%r", pid, symbol, message)
        if alert:
            self._alert(f"error:{pid or symbol}", f"end-of-day flatten failed for {symbol or '?'}", [message])

    def _alert(self, key: str, subject: str, lines: list[str]) -> None:
        full = f"{self._day.isoformat() if self._day else ''}:{key}"
        if full in self._alerted:
            return
        self._alerted.add(full)
        if self.alert_fn is None:
            return
        try:
            self.alert_fn(f"eod:{full}", subject, lines)
        except Exception:
            log.exception("alert failed")

    # ------------------------------------------------------------------ tick

    def tick(self) -> dict[str, Any]:
        """One check. Flattens when the market is open and the flatten time has passed.
        Returns (and keeps in `.status`) what it saw and did."""
        now = self.clock()
        self._roll(now)
        if not self.enabled:
            self.status = self._base_status("disabled")
            return self.status
        st = self._base_status("unknown")
        st["last_run_at"] = now.isoformat()
        try:
            client = self.ex.client()
            mc = market_clock(client)
        except Exception as e:
            st["error"] = f"market clock unavailable: {type(e).__name__}: {e}"
            self.status = st
            log.warning("event=eod_clock_failed error=%s", e)
            return st
        close, flat_at, cut_at = self.times(mc)
        st.update(market_open=mc.is_open, close_at=_iso(close), flatten_at=_iso(flat_at), cutoff_at=_iso(cut_at))
        if not mc.is_open or close is None:
            st["state"] = "closed"
        elif now < flat_at:
            st["state"] = "waiting"
        else:
            self._cancelled = set()
            try:
                self._flatten(client, now, st)
            except Exception as e:
                st["error"] = f"{type(e).__name__}: {e}"
                log.exception("event=eod_flatten_failed")
            remaining = self._remaining()
            st["remaining"] = remaining
            st["state"] = "flat" if not remaining else "flattening"
            if remaining and now >= close - timedelta(minutes=self.alert_minutes):
                self._alert(
                    "not_flat", f"{len(remaining)} dayTrader trade(s) still open at the close",
                    [f"#{r['proposal_id']} {r['symbol']} {r['status']}" for r in remaining]
                    + ["Close them on the dashboard (Positions & orders) or in the Alpaca paper dashboard."],
                )  # fmt: skip
        st["actions"], st["errors"] = list(self._actions), list(self._errors)
        self.status = st
        return st

    def _remaining(self) -> list[dict]:
        with self.sf() as s:
            rows = s.scalars(select(Proposal).where(Proposal.status.in_(WORKING)).order_by(Proposal.id)).all()
            return [{"proposal_id": p.id, "symbol": p.symbol, "status": p.status} for p in rows]

    def _flatten(self, client, now: datetime, st: dict) -> None:
        with self.sf() as s:
            work = [(p.id, p.status) for p in s.scalars(select(Proposal).where(Proposal.status.in_(WORKING)).order_by(Proposal.id))]
        for pid, status in work:
            if status == S.APPROVED.value:
                self._cancel_approved(pid)
        self._cancel_open_orders(client, st)
        positions = signed_positions(client.get_all_positions())
        allotted: dict[str, float] = {}
        for pid, status in work:
            if status != S.APPROVED.value:
                try:
                    self._flatten_one(client, pid, positions, allotted)
                except LiveTradingRefused:
                    raise
                except Exception as e:
                    self._error(pid, None, f"{type(e).__name__}: {e}")
        # positions dayTrader does not own (or owns only part of): reported, never touched
        with self.sf() as s:
            ours: dict[str, float] = {}
            for p in s.scalars(select(Proposal).where(Proposal.status == S.FILLED.value)):
                q = float((p.order.filled_qty if p.order else None) or p.shares)
                ours[p.symbol] = ours.get(p.symbol, 0.0) + (q if p.side == "long" else -q)
        for sym, q in sorted(positions.items()):
            extra = q - ours.get(sym, 0.0)
            if abs(extra) > 1e-9:
                st["left_alone"].append({
                    "kind": "position", "symbol": sym, "qty": q, "detail":
                    f"{extra:+g} shares not opened by dayTrader: left alone" if ours.get(sym) else "not opened by dayTrader: left alone",
                })  # fmt: skip

    def _cancel_approved(self, pid: int) -> None:
        with self.ex._lock, self.sf() as s:  # the executor's lock: never race a submit
            p = P.get(pid, session=s)
            if p.status != S.APPROVED.value or p.orders:
                return
            P.cancel(pid, "system", "eod_flatten: past the end-of-day flatten time, no new entries", now=self.clock(), session=s)
            s.commit()
            s.refresh(p)
            _publish(p)
            self._act(pid, p.symbol, "cancel_approved", "approved but not yet sent: cancelled")

    def _cancel(self, client, oid: str) -> bool:
        if oid in self._cancelled:
            return False
        try:
            assert_paper_client(client)
            client.cancel_order_by_id(oid)
            self._cancelled.add(oid)
            return True
        except LiveTradingRefused:
            raise
        except Exception as e:
            log.info("event=eod_cancel_failed order_id=%s error=%s", oid, e)  # e.g. already filled: next tick sees it
            return False

    def _cancel_open_orders(self, client, st: dict) -> None:
        """Cancel every open order dayTrader created (entries, legs, strays) except the
        flatten exits themselves; report the rest."""
        from alpaca.trading.enums import QueryOrderStatus
        from alpaca.trading.requests import GetOrdersRequest

        orders = client.get_orders(filter=GetOrdersRequest(status=QueryOrderStatus.OPEN, nested=True, limit=500)) or []
        for o in orders:
            with self.sf() as s:
                owner = owner_of(s, o)
                if owner is None:
                    st["left_alone"].append({"kind": "order", "symbol": getattr(o, "symbol", None), "order": order_summary(o),
                                             "detail": "not created by dayTrader: left alone"})  # fmt: skip
                    continue
                if is_eod_order(o):
                    continue
                for part in _open_parts(o):
                    if self._cancel(client, str(part.id)):
                        what = "entry order" if part is o and owner.status == S.SUBMITTED.value else "order"
                        self._act(owner.id, owner.symbol, "cancel_order", f"cancelled {what} {part.id} ({_status(part)})", s)

    def _flatten_one(self, client, pid: int, positions: dict[str, float], allotted: dict[str, float]) -> None:
        from alpaca.trading.requests import GetOrderByIdRequest

        with self.sf() as s:
            p = P.get(pid, session=s)
            o = p.order
            if o is None or not o.broker_order_id:
                return
            bo = client.get_order_by_id(o.broker_order_id, filter=GetOrderByIdRequest(nested=True))
            if p.status == S.SUBMITTED.value:
                # the parent may not have been in the open list (e.g. over 500 open orders)
                for part in _open_parts(bo)[:1]:
                    if self._cancel(client, str(part.id)):
                        self._act(pid, p.symbol, "cancel_order", f"cancelled entry order {part.id} ({_status(part)})", s)
                return  # the order sync records CANCELLED / FILLED; a FILLED one is closed next tick
            if p.status != S.FILLED.value:
                return
            legs = list(getattr(bo, "legs", None) or [])
            if any(_status(leg) == "filled" for leg in legs):
                return  # stop or target filled: the order sync records that exit
            exit_coid = eod_client_order_id(p)
            ex = self.ex._find(client, exit_coid)
            if ex is not None:
                self._settle_exit(s, p, ex)
                return
            working = [leg for leg in legs if _status(leg) not in DEAD_STATUSES and _status(leg) != "filled"]
            if working:
                sent = [leg for leg in _open_parts(bo) if leg is not bo]
                for leg in sent:
                    if self._cancel(client, str(leg.id)):
                        self._act(pid, p.symbol, "cancel_leg", f"cancelled bracket leg {leg.id}", s)
                bo = client.get_order_by_id(o.broker_order_id, filter=GetOrderByIdRequest(nested=True))
                legs = list(getattr(bo, "legs", None) or [])
                if any(_status(leg) == "filled" for leg in legs):
                    return
                if any(_status(leg) not in DEAD_STATUSES for leg in legs):
                    return  # pending_cancel: the shares are still held; next tick
            self._submit_exit(client, s, p, positions, allotted)

    def _submit_exit(self, client, s: Session, p: Proposal, positions: dict[str, float], allotted: dict[str, float]) -> None:
        from alpaca.trading.enums import OrderSide, TimeInForce
        from alpaca.trading.requests import MarketOrderRequest

        sign = 1 if p.side == "long" else -1
        want = int((p.order.filled_qty if p.order else None) or p.shares)
        have = max(0.0, sign * positions.get(p.symbol, 0.0)) - allotted.get(p.symbol, 0.0)
        qty = int(min(want, have))
        if qty < 1:
            self._error(p.id, p.symbol, f"no {p.side} {p.symbol} position at the broker to close ({want} shares expected): "
                                        "check the paper account")  # fmt: skip
            return
        allotted[p.symbol] = allotted.get(p.symbol, 0.0) + qty
        coid = eod_client_order_id(p)
        req = MarketOrderRequest(
            symbol=p.symbol, qty=qty, side=OrderSide.SELL if sign > 0 else OrderSide.BUY,
            time_in_force=TimeInForce.DAY, client_order_id=coid,
        )  # fmt: skip
        try:
            assert_paper_client(client)
            ex = client.submit_order(req)
        except LiveTradingRefused:
            raise
        except Exception as e:
            ex = self.ex._find(client, coid)  # the request may have gone through
            if ex is None:
                self._error(p.id, p.symbol, f"exit order for {qty} {p.symbol} refused by the broker: {e}")
                return
        note = f"market exit {qty} {p.symbol} sent (order {getattr(ex, 'id', '?')})"
        if qty < want:
            note += f"; only {qty} of {want} shares were at the broker"
        self._act(p.id, p.symbol, "exit_sent", note, s)
        self._settle_exit(s, p, ex)

    def _settle_exit(self, s: Session, p: Proposal, ex: Any) -> None:
        st = _status(ex)
        price = _f(getattr(ex, "filled_avg_price", None))
        if st == "filled" and price is not None:
            s.refresh(p)
            if p.status != S.FILLED.value:
                return
            P.close(p.id, price, "eod_flatten", closed_at=_dt(getattr(ex, "filled_at", None)) or self.clock(),
                    actor="system", session=s)  # fmt: skip
            s.commit()
            s.refresh(p)
            _publish(p)
            log.info("event=eod_flatten_closed proposal_id=%s price=%s pnl=%s", p.id, price, p.order.realized_pnl)
        elif st in DEAD_STATUSES:
            self._error(p.id, p.symbol, f"exit order {getattr(ex, 'id', '?')} was {st} by the broker")
