"""Guards for the fake-money-only rule."""

import re
from pathlib import Path

import pytest

from daytrader import broker
from daytrader.broker import LiveTradingRefused, check_paper_keys

SRC = Path(broker.__file__).resolve().parent


def test_paper_constant_is_true():
    assert broker.PAPER_ONLY is True


def test_live_keys_refused():
    with pytest.raises(LiveTradingRefused):
        check_paper_keys("AKXXXXXXXXXXXXXXXX")


def test_paper_keys_accepted():
    check_paper_keys("PKXXXXXXXXXXXXXXXX")


def test_no_live_switch_in_settings():
    from daytrader.config import Settings

    fields = set(Settings.model_fields)
    assert not {f for f in fields if "live" in f or "trading_mode" in f}


def test_trading_client_only_created_in_broker():
    offenders = []
    for path in SRC.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        if re.search(r"paper\s*=\s*False", text):
            offenders.append(f"{path.name}: paper=False")
        if path.name != "broker.py" and re.search(r"TradingClient\s*\(", text):
            offenders.append(f"{path.name}: constructs TradingClient")
    assert not offenders, offenders
