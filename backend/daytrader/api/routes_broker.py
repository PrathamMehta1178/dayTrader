"""Paper-account endpoints. The client always comes from `broker.get_trading_client()`
(paper only, live keys refused); tests inject a fake through `create_app`."""

from __future__ import annotations

import logging
from enum import Enum
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request

from ..broker import LiveTradingRefused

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
