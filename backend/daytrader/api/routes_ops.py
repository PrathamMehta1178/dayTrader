"""Broker health for the dashboard banner: reconciliation warnings (#32) and the end-of-day
flatten schedule and progress (#33). Reads what the background monitors last saw; it never
calls the broker itself, so it is cheap to poll."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request

router = APIRouter(prefix="/api/health", tags=["meta"])


@router.get("/broker")
def broker_health(request: Request) -> dict[str, Any]:
    flattener = getattr(request.app.state, "flattener", None)
    reconciler = getattr(request.app.state, "reconciler", None)
    reconcile = reconciler.last if reconciler is not None else None
    flatten = flattener.status if flattener is not None else None
    warnings = list((reconcile or {}).get("warnings") or [])
    for e in (flatten or {}).get("errors") or []:
        warnings.append({"code": "flatten_error", "severity": "error", "message": e["message"],
                         "symbol": e.get("symbol"), "proposal_id": e.get("proposal_id")})  # fmt: skip
    if flatten and flatten.get("error"):
        warnings.append({"code": "flatten_unavailable", "severity": "warn", "message": flatten["error"],
                         "symbol": None, "proposal_id": None})  # fmt: skip
    monitoring = flattener is not None or reconciler is not None
    return {
        "paper_only": True,
        "monitoring": monitoring,
        "detail": None if monitoring else "broker monitoring is not running (EXECUTION_ENABLED=false or not `daytrader serve`)",
        "ok": not any(w.get("severity") in ("warn", "error") for w in warnings),
        "warnings": warnings,
        "reconcile": reconcile,
        "flatten": flatten,
    }
