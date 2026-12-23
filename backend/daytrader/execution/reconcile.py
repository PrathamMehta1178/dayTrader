"""Broker reconciliation (#32): does the proposal store agree with the Alpaca paper account?

Runs once at startup and then every `reconcile_seconds`. What it fixes, always through the
proposal service's transitions (so each fix is in the audit log):

    SUBMITTED / FILLED whose broker order moved on   -> the order sync's own mapping
                                                        (FILLED / CANCELLED / CLOSED)
    APPROVED whose order is at the broker            -> SUBMITTED (a crash between send
                                                        and record; found by client_order_id)
    open order dayTrader created for a proposal that
    is already finished (CANCELLED, CLOSED, ...)     -> cancelled (paper guard checked)

What it only reports (warnings in `.last`, on `/api/health/broker`, and, when a proposal
is involved, once as a note in that proposal's audit log):

    unknown_position      a broker position dayTrader did not open (left alone)
    extra_shares          more shares at the broker than dayTrader's trades hold
    position_short_fall   fewer (or none): dayTrader thinks it holds shares the broker has not
    order_missing         a SUBMITTED / FILLED proposal whose broker order cannot be found
    approved_not_sent     APPROVED for a while, no order at the broker
    foreign_order         an open order dayTrader did not create (left alone)
    held_overnight        market closed with a dayTrader trade still open (alerts)

The broker is only read, except for the order-sync fixes and the stray-order cancel above.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import datetime, timedelta
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from .. import proposals as P
from ..broker import LiveTradingRefused, assert_paper_client
from ..proposals.models import Proposal
from .alpaca import OPEN_STATUSES, PaperExecutor, _status, client_order_id, is_eod_order, owner_of, utcnow
from .eod import NY, AlertFn, market_clock, order_summary, signed_positions

log = logging.getLogger("daytrader.execution.reconcile")

S = P.ProposalStatus
WORKING = (S.APPROVED.value, S.SUBMITTED.value, S.FILLED.value)
SEVERITY = {
    "unknown_position": "info", "foreign_order": "info", "extra_shares": "info",
    "position_short_fall": "warn", "order_missing": "warn", "approved_not_sent": "warn",
    "held_overnight": "error", "broker_unreachable": "error",
}  # fmt: skip


def _warning(code: str, message: str, *, symbol: str | None = None, proposal_id: int | None = None, **extra) -> dict:
    return {"code": code, "severity": SEVERITY.get(code, "warn"), "message": message, "symbol": symbol,
            "proposal_id": proposal_id, **extra}  # fmt: skip


class Reconciler:
    def __init__(
        self,
        session_factory: sessionmaker[Session],
        executor: PaperExecutor,
        *,
        interval_seconds: float = 60,
        approved_grace: timedelta = timedelta(minutes=2),
        alert: AlertFn | None = None,
        clock: Callable[[], datetime] = utcnow,
    ) -> None:
        self.sf = session_factory
        self.ex = executor
        self.interval = timedelta(seconds=interval_seconds)
        self.approved_grace = approved_grace
        self.alert_fn = alert
        self.clock = clock
        self.last: dict[str, Any] | None = None
        self._last_run: datetime | None = None
        self._noted: set[tuple[int, str]] = set()
        self._alerted: set[str] = set()

    @classmethod
    def from_settings(cls, session_factory, executor, settings=None, alert: AlertFn | None = None) -> Reconciler:
        from ..config import get_settings

        s = settings or get_settings()
        return cls(session_factory, executor, interval_seconds=s.reconcile_seconds, alert=alert)

    def maybe_run(self) -> dict[str, Any] | None:
        """Run if due: the first call (startup), then every `interval_seconds`."""
        now = self.clock()
        if self._last_run is not None and now - self._last_run < self.interval:
            return None
        self._last_run = now
        return self.run()

    # ------------------------------------------------------------------ run

    def run(self) -> dict[str, Any]:
        now = self.clock()
        warnings: list[dict] = []
        fixes: list[dict] = []
        report: dict[str, Any] = {"checked_at": now.isoformat(), "ok": True, "warnings": warnings, "fixes": fixes,
                                  "market_open": None, "positions": 0, "open_orders": 0}  # fmt: skip
        try:
            client = self.ex.client()
            self._settle(client, now, warnings, fixes)
            positions = list(client.get_all_positions() or [])
            from alpaca.trading.enums import QueryOrderStatus
            from alpaca.trading.requests import GetOrdersRequest

            orders = list(client.get_orders(filter=GetOrdersRequest(status=QueryOrderStatus.OPEN, nested=True, limit=500)) or [])
            try:
                report["market_open"] = market_clock(client).is_open
            except Exception as e:
                log.info("market clock unavailable: %s", e)
            report["positions"], report["open_orders"] = len(positions), len(orders)
            self._orders(client, orders, warnings, fixes)
            self._positions(positions, warnings)
            if report["market_open"] is False:
                self._overnight(warnings)
        except LiveTradingRefused as e:
            warnings.append(_warning("broker_unreachable", f"broker refused: {e}"))
        except Exception as e:
            log.warning("event=reconcile_failed error=%s", e)
            warnings.append(_warning("broker_unreachable", f"could not reach the paper broker: {type(e).__name__}: {e}"))
        report["ok"] = not any(w["severity"] != "info" for w in warnings)
        self._note(warnings, now)
        self.last = report
        if warnings or fixes:
            log.info("event=reconcile warnings=%d fixes=%d", len(warnings), len(fixes))
        return report

    def _settle(self, client, now: datetime, warnings: list, fixes: list) -> None:
        """Bring SUBMITTED / FILLED / APPROVED proposals up to date with their orders."""
        with self.sf() as s:
            work = [(p.id, p.status, p.symbol) for p in s.scalars(
                select(Proposal).where(Proposal.status.in_(WORKING)).order_by(Proposal.id))]  # fmt: skip
        for pid, status, symbol in work:
            with self.sf() as s:
                try:
                    if status == S.APPROVED.value:
                        self._approved(s, client, pid, now, warnings, fixes)
                        continue
                    before = status
                    n = self.ex._sync_one(s, client, pid)
                    s.commit()
                    if n:
                        after = P.get(pid, session=s).status
                        fixes.append({"proposal_id": pid, "symbol": symbol, "fix": f"{before} -> {after} from the broker order"})
                except LiveTradingRefused:
                    raise
                except Exception as e:
                    s.rollback()
                    if "not found" in str(e).lower() or "404" in str(e):
                        warnings.append(_warning("order_missing", f"#{pid} {symbol} is {status} but its broker order "
                                                 f"cannot be found: {e}", symbol=symbol, proposal_id=pid))  # fmt: skip
                    else:
                        log.warning("reconcile of proposal %s failed: %s", pid, e)

    def _approved(self, s: Session, client, pid: int, now: datetime, warnings: list, fixes: list) -> None:
        with self.ex._lock:
            p = P.get(pid, session=s)
            if p.status != S.APPROVED.value or p.orders:
                return
            if p.decided_at is not None and now - p.decided_at < self.approved_grace:
                return  # the submit may still be on its way
            o = self.ex._find(client, client_order_id(p))
            if o is not None and str(getattr(o, "symbol", p.symbol)).upper() == p.symbol:
                P.mark_submitted(p.id, str(o.id), now=now, session=s)
                s.commit()
                fixes.append({"proposal_id": p.id, "symbol": p.symbol, "fix": f"APPROVED -> SUBMITTED: order {o.id} found at the broker"})
                return
        warnings.append(_warning("approved_not_sent", f"#{pid} {p.symbol} was approved but no order reached the broker",
                                 symbol=p.symbol, proposal_id=pid))  # fmt: skip

    def _orders(self, client, orders: list, warnings: list, fixes: list) -> None:
        for o in orders:
            with self.sf() as s:
                owner = owner_of(s, o)
                if owner is None:
                    warnings.append(_warning("foreign_order", f"open order {getattr(o, 'id', '?')} ({getattr(o, 'symbol', '?')}) "
                                             "was not created by dayTrader: left alone",
                                             symbol=getattr(o, "symbol", None), order=order_summary(o)))  # fmt: skip
                    continue
                if owner.status in WORKING:
                    continue
                # dayTrader's own order for a trade that is already finished: nothing should be working
                parts = [x for x in [o, *(getattr(o, "legs", None) or [])] if _status(x) in OPEN_STATUSES and _status(x) != "pending_cancel"]
                for part in parts:
                    try:
                        assert_paper_client(client)
                        client.cancel_order_by_id(str(part.id))
                    except LiveTradingRefused:
                        raise
                    except Exception as e:
                        log.info("stray cancel %s failed: %s", part.id, e)
                        continue
                    what = "flatten exit" if is_eod_order(part) else "order"
                    msg = f"cancelled stray {what} {part.id}: proposal #{owner.id} is already {owner.status}"
                    fixes.append({"proposal_id": owner.id, "symbol": owner.symbol, "fix": msg})
                    P.record_check(owner.id, "reconcile", {"fix": msg}, actor="system", note=f"reconcile: {msg}",
                                   now=self.clock(), session=s)  # fmt: skip
                    s.commit()

    def _ours(self) -> dict[str, list[tuple[int, float]]]:
        """symbol -> [(proposal id, signed filled qty)] for FILLED proposals."""
        out: dict[str, list[tuple[int, float]]] = {}
        with self.sf() as s:
            for p in s.scalars(select(Proposal).where(Proposal.status == S.FILLED.value).order_by(Proposal.id)):
                q = float((p.order.filled_qty if p.order else None) or p.shares)
                out.setdefault(p.symbol, []).append((p.id, q if p.side == "long" else -q))
        return out

    def _positions(self, positions: list, warnings: list) -> None:
        broker = signed_positions(positions)
        ours = self._ours()
        for sym, q in sorted(broker.items()):
            mine = sum(x for _, x in ours.get(sym, []))
            if not ours.get(sym):
                warnings.append(_warning("unknown_position", f"{sym}: {q:+g} shares at the broker that dayTrader did not "
                                         "open: left alone", symbol=sym, qty=q))  # fmt: skip
            elif (mine > 0 and q > mine) or (mine < 0 and q < mine):
                warnings.append(_warning("extra_shares", f"{sym}: broker holds {q:+g}, dayTrader's trades {mine:+g}: "
                                         "the rest is not dayTrader's and is left alone", symbol=sym, qty=q))  # fmt: skip
        for sym, rows in sorted(ours.items()):
            mine = sum(x for _, x in rows)
            q = broker.get(sym, 0.0)
            if (mine > 0 and q < mine) or (mine < 0 and q > mine):
                for pid, _ in rows:
                    warnings.append(_warning(
                        "position_short_fall",
                        f"#{pid} {sym} is FILLED ({mine:+g} shares) but the broker holds {q:+g}: closed outside "
                        "dayTrader? The order sync records it once the exit order is found",
                        symbol=sym, proposal_id=pid, qty=q,
                    ))  # fmt: skip

    def _overnight(self, warnings: list) -> None:
        with self.sf() as s:
            rows = s.scalars(select(Proposal).where(Proposal.status.in_([S.SUBMITTED.value, S.FILLED.value]))).all()
            held = [(p.id, p.symbol, p.status) for p in rows]
        for pid, sym, status in held:
            warnings.append(_warning("held_overnight", f"#{pid} {sym} is still {status} while the market is closed",
                                     symbol=sym, proposal_id=pid))  # fmt: skip
        if held:
            key = f"overnight:{self.clock().astimezone(NY).date().isoformat()}"
            if key not in self._alerted:
                self._alerted.add(key)
                if self.alert_fn is not None:
                    try:
                        self.alert_fn(f"reconcile:{key}", f"{len(held)} dayTrader trade(s) open with the market closed",
                                      [f"#{pid} {sym} {status}" for pid, sym, status in held])  # fmt: skip
                    except Exception:
                        log.exception("alert failed")

    def _note(self, warnings: list, now: datetime) -> None:
        """Each (proposal, warning code) goes into that proposal's audit log once."""
        for w in warnings:
            pid = w.get("proposal_id")
            if pid is None or (pid, w["code"]) in self._noted:
                continue
            self._noted.add((pid, w["code"]))
            with self.sf() as s:
                try:
                    p = P.get(pid, session=s)
                    if any(r.get("code") == w["code"] for r in (p.trail or {}).get("reconcile") or []):
                        continue  # noted before a restart
                    P.record_check(pid, "reconcile", w, actor="system", note=f"reconcile warning: {w['message']}", now=now, session=s)
                    s.commit()
                except Exception:
                    s.rollback()
                    log.exception("could not note reconcile warning on proposal %s", pid)
