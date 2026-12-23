"""Paper-account endpoints. The client always comes from `broker.get_trading_client()`
(paper only, live keys refused); tests inject a fake through `create_app`. The one
endpoint that writes (close a position) also checks `broker.assert_paper_client()`."""

from __future__ import annotations

import logging
import time as _time
from datetime import datetime, time, timedelta
from enum import Enum
from typing import Any
from zoneinfo import ZoneInfo

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..broker import LiveTradingRefused, assert_paper_client
from ..proposals.models import Order, Proposal
from .deps import get_session, now

log = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["broker"])

ACCOUNT_FIELDS = (
    "account_number", "status", "currency", "equity", "last_equity", "cash", "buying_power",
    "portfolio_value", "long_market_value", "short_market_value", "daytrade_count",
    "pattern_day_trader", "trading_blocked",
)  # fmt: skip
POSITION_FIELDS = (
    "symbol", "side", "qty", "avg_entry_price", "current_price", "lastday_price", "market_value",
    "cost_basis", "unrealized_pl", "unrealized_plpc", "unrealized_intraday_pl", "change_today",
)  # fmt: skip
ORDER_FIELDS = (
    "id", "client_order_id", "symbol", "side", "type", "order_class", "time_in_force", "status",
    "qty", "filled_qty", "filled_avg_price", "limit_price", "stop_price", "created_at",
    "submitted_at", "filled_at", "canceled_at",
)  # fmt: skip
NUMERIC = {
    "equity", "last_equity", "cash", "buying_power", "portfolio_value", "long_market_value",
    "short_market_value", "qty", "avg_entry_price", "current_price", "lastday_price", "market_value",
    "cost_basis", "unrealized_pl", "unrealized_plpc", "unrealized_intraday_pl", "change_today",
    "filled_qty", "filled_avg_price", "limit_price", "stop_price",
}  # fmt: skip


def _val(key: str, v: Any) -> Any:
    if isinstance(v, Enum):
        v = v.value
    if hasattr(v, "isoformat"):
        return v.isoformat()
    if key in NUMERIC and v is not None:
        try:
            return float(v)
        except (TypeError, ValueError):
            return None
    if v is not None and not isinstance(v, (bool, int, float, str)):
        return str(v)
    return v


def _pick(obj: Any, fields: tuple[str, ...]) -> dict[str, Any]:
    return {f: _val(f, getattr(obj, f, None)) for f in fields}


def _order(o: Any) -> dict[str, Any]:
    d = _pick(o, ORDER_FIELDS)
    d["legs"] = [_pick(leg, ORDER_FIELDS) for leg in (getattr(o, "legs", None) or [])]
    return d


def _client(request: Request):
    try:
        return request.app.state.trading_client_factory()
    except LiveTradingRefused as e:
        raise HTTPException(503, f"broker refused: {e}") from None
    except RuntimeError as e:  # keys not configured
        raise HTTPException(503, f"paper broker not configured: {e}") from None


def _call(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except Exception as e:
        log.warning("broker call failed: %s", e)
        raise HTTPException(502, f"paper broker error: {e}") from None


@router.get("/account")
def account(request: Request) -> dict:
    a = _call(_client(request).get_account)
    return _pick(a, ACCOUNT_FIELDS) | {"paper": True}


@router.get("/positions")
def positions(request: Request) -> dict:
    items = [_pick(p, POSITION_FIELDS) for p in _call(_client(request).get_all_positions)]
    return {"items": items, "count": len(items)}


@router.get("/orders")
def orders(
    request: Request,
    status: str = Query("open", pattern="^(open|closed|all)$"),
    limit: int = Query(100, ge=1, le=500),
) -> dict:
    from alpaca.trading.enums import QueryOrderStatus
    from alpaca.trading.requests import GetOrdersRequest

    req = GetOrdersRequest(status=QueryOrderStatus(status), limit=limit, nested=True)
    items = [_order(o) for o in _call(_client(request).get_orders, filter=req)]
    return {"items": items, "count": len(items)}


# ---------------------------------------------------------------- close a position (#29)

NY = ZoneInfo("America/New_York")
CLOSE_RETRIES = 5


@router.post("/positions/{symbol}/close")
def close_position(symbol: str, request: Request) -> dict:
    """Flatten one position at market. Its open orders (the bracket's stop and target legs
    hold the shares) are cancelled first. The order sync then records the exit on the
    proposal as a manual close."""
    symbol = symbol.upper()
    client = _client(request)
    try:
        assert_paper_client(client)
    except LiveTradingRefused as e:
        raise HTTPException(503, f"broker refused: {e}") from None
    from alpaca.trading.enums import QueryOrderStatus
    from alpaca.trading.requests import GetOrdersRequest

    open_orders = _call(
        client.get_orders, filter=GetOrdersRequest(status=QueryOrderStatus.OPEN, symbols=[symbol], nested=True)
    )
    cancelled = []
    for o in open_orders or []:
        _call(client.cancel_order_by_id, str(o.id))
        cancelled.append(str(o.id))
    sleep = getattr(request.app.state, "sleep", None) or _time.sleep
    last: Exception | None = None
    for attempt in range(CLOSE_RETRIES):
        try:
            order = client.close_position(symbol)
            log.info("event=position_close symbol=%s cancelled=%s", symbol, cancelled)
            return {"symbol": symbol, "cancelled_orders": cancelled, "close_order": _order(order)}
        except Exception as e:  # legs may still be pending_cancel: give them a moment
            last = e
            if attempt < CLOSE_RETRIES - 1:
                sleep(0.5)
    log.warning("close %s failed: %s", symbol, last)
    raise HTTPException(502, f"paper broker error closing {symbol}: {last}")


# ---------------------------------------------------------------- P&L (#29)


def _today_bounds(at: datetime) -> tuple[datetime, datetime]:
    d = at.astimezone(NY).date()
    start = datetime.combine(d, time(0), NY)
    return start, start + timedelta(days=1)


def _trade(p: Proposal, o: Order | None) -> dict:
    return {
        "proposal_id": p.id,
        "symbol": p.symbol,
        "side": p.side,
        "strategy": p.strategy,
        "status": p.status,
        "shares": p.shares,
        "entry": p.entry,
        "stop": p.stop,
        "target": p.target,
        **({} if o is None else {k: v for k, v in o.to_dict().items() if k not in ("id", "proposal_id")}),
    }


@router.get("/pnl")
def pnl(request: Request, s: Session = Depends(get_session)) -> dict:
    """Realized and unrealized P&L. Broker side: today's change in equity, unrealized P&L
    of open positions, and realized today = day change - today's unrealized change.
    Journal side: dayTrader's own trades (closed today and still open) from the proposals."""
    at = now(request)
    lo, hi = _today_bounds(at)
    closed = s.execute(
        select(Proposal, Order)
        .join(Order, Order.proposal_id == Proposal.id)
        .where(Order.exit_at >= lo, Order.exit_at < hi, Order.realized_pnl.is_not(None))
        .order_by(Order.exit_at)
    ).all()
    open_rows = s.scalars(
        select(Proposal).where(Proposal.status.in_(["SUBMITTED", "FILLED"])).order_by(Proposal.id)
    ).all()
    out: dict[str, Any] = {
        "journal": {
            "realized_pl_today": round(sum(o.realized_pnl or 0 for _, o in closed), 2),
            "closed_today": [_trade(p, o) for p, o in closed],
            "open": [_trade(p, p.order) for p in open_rows],
        },
        "broker": None,
        "broker_error": None,
    }
    try:
        client = _client(request)
        a = _call(client.get_account)
        positions = _call(client.get_all_positions)
    except HTTPException as e:
        out["broker_error"] = str(e.detail)
        return out
    num = lambda v: float(v) if v not in (None, "") else 0.0  # noqa: E731
    equity, last_equity = num(getattr(a, "equity", None)), num(getattr(a, "last_equity", None))
    day = equity - last_equity if last_equity else 0.0
    unreal = sum(num(getattr(p, "unrealized_pl", None)) for p in positions)
    unreal_today = sum(num(getattr(p, "unrealized_intraday_pl", None)) for p in positions)
    out["broker"] = {
        "equity": round(equity, 2),
        "day_pl": round(day, 2),
        "unrealized_pl": round(unreal, 2),
        "unrealized_intraday_pl": round(unreal_today, 2),
        "realized_pl_today": round(day - unreal_today, 2),
        "open_positions": len(positions),
    }
    return out
