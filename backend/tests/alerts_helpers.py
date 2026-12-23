"""Shared helpers for the explain / notify / followup tests: in-memory store, proposals
with a realistic trail, and a fake Ollama (httpx MockTransport). Nothing touches the
network or a real SMTP server."""

from __future__ import annotations

import json
from datetime import datetime, timezone

import httpx2 as httpx
import numpy as np
import pandas as pd

from daytrader import proposals as P
from daytrader.explain import OllamaClient
from daytrader.risk import AccountState, RiskConfig, evaluate
from daytrader.strategies.base import Check, Setup

NY = "America/New_York"
T0 = datetime(2026, 12, 1, 15, 25, tzinfo=timezone.utc)  # 10:25 ET

ML = {
    "probability": 0.452,
    "expected_r": 0.231,
    "threshold": 0.2,
    "passed": True,
    "model_version": "m1",
    "score": 0.231,
    "base_value": -0.1,
    "contributions": [
        {"feature": "rel_volume", "label": "Relative volume", "value": 2.5, "contribution": 0.31},
        {"feature": "rsi", "label": "RSI", "value": 61.0, "contribution": -0.12},
        {"feature": "atr_pct", "label": "ATR %", "value": 0.8, "contribution": 0.02},
        {"feature": "gap", "label": "Gap", "value": 0.1, "contribution": 0.01},
    ],
}


def make_setup(symbol="AAPL", side="long", when=T0):
    entry, stop, target = (100.0, 99.0, 102.0) if side == "long" else (100.0, 101.0, 98.0)
    return Setup(
        symbol, "orb", side, pd.Timestamp(when).tz_convert(NY), entry, stop, target,
        checks=[
            Check("breakout", np.bool_(True), np.float64(100.5), "> OR high 100.2", "First close beyond the opening range"),
            Check("relative_volume", True, 2.5, ">= 1.5x"),
        ],
        features={"rel_volume": np.float64(2.5), "rsi": 61.0},
    )  # fmt: skip


def new_proposal(session=None, *, symbol="AAPL", side="long", ml=ML, now=T0, shadow: str | None = None, ttl=5):
    setup = make_setup(symbol, side, now)
    dec = evaluate(setup, AccountState(equity=100_000.0, buying_power=400_000.0), now, 120, RiskConfig())
    if shadow:
        p = P.create_shadow(setup, shadow, dec, ml=ml, now=now, session=session)
    else:
        p = P.create_from_setup(setup, dec, ml=ml, ttl_minutes=ttl, now=now, session=session)
    if session is not None:
        session.commit()
    return p.id


def ollama_ok(text: str, calls: list | None = None):
    """MockTransport that answers every /api/chat with `text` (or a list, one per call)."""
    answers = list(text) if isinstance(text, list) else None

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if calls is not None:
            calls.append(body)
        content = answers.pop(0) if answers is not None else text
        return httpx.Response(200, json={"model": body["model"], "message": {"role": "assistant", "content": content}})

    return httpx.MockTransport(handler)


def ollama_down():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    return httpx.MockTransport(handler)


def client(transport) -> OllamaClient:
    return OllamaClient("http://ollama.test", "qwen2.5:7b", timeout=5, transport=transport)


GOOD = (
    "AAPL long (orb) at 10:25 ET: entry 100.00, stop 99.00, target 102.00, 250 shares, max loss $250.00. "
    "The breakout and relative volume checks passed and the model's expected net R of 0.231 cleared its 0.2 threshold.\n"
    "Risks to watch: - RSI pushed the model score down - max loss if the stop is hit is $250.00"
)
