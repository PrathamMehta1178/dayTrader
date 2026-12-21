from datetime import datetime, timezone
from types import SimpleNamespace

import pandas as pd
import pytest

from daytrader.risk import AccountState, RiskConfig, account_state_from_alpaca, evaluate
from daytrader.strategies.base import Setup

NOW = datetime(2026, 12, 1, 15, 0, tzinfo=timezone.utc)
CFG = RiskConfig(
    risk_per_trade_pct=0.5,
    max_daily_loss_pct=2.0,
    max_open_positions=3,
    no_entry_minutes_before_close=15,
    max_position_pct=25.0,
)


def setup(symbol="AAPL", side="long", entry=100.0, stop=99.0, target=102.0):
    return Setup(symbol, "orb", side, pd.Timestamp("2026-12-01 10:00", tz="America/New_York"), entry, stop, target)


def acct(**kw):
    base = dict(equity=100_000.0, buying_power=400_000.0)
    base.update(kw)
    return AccountState(**base)


def check(decision, name):
    return next(c for c in decision.checks if c.name == name)


def failed(decision):
    return {c.name for c in decision.checks if not c.passed}


def test_happy_path_sizing_arithmetic():
    d = evaluate(setup(), acct(), NOW, 120, CFG)
    assert d.approved
    # 100k x 0.5% = $500 risk; $500 / $1 = 500 shares; position cap 25k / 100 = 250 shares
    s = d.sizing
    assert s["risk_dollars"] == 500.0
    assert s["raw_shares"] == 500
    assert s["position_cap_shares"] == 250
    assert s["buying_power_cap_shares"] == 4000
    assert d.shares == 250
    assert s["binding_constraint"] == "position_value_cap"
    assert s["position_value"] == 25_000.0
    assert s["dollars_at_risk"] == 250.0
    assert len(s["steps"]) == 5
    assert not failed(d)


def test_risk_budget_binds_when_stop_is_wide():
    d = evaluate(setup(entry=100, stop=96), acct(), NOW, 120, CFG)
    assert d.shares == 125  # 500 / 4
    assert d.sizing["binding_constraint"] == "risk"


def test_short_side_risk_per_share():
    d = evaluate(setup(side="short", entry=50, stop=52, target=46), acct(), NOW, 120, CFG)
    assert d.approved
    assert d.sizing["risk_per_share"] == 2.0
    assert d.shares == 250  # 500 / 2 = 250; cap 25k / 50 = 500


def test_buying_power_caps_size():
    d = evaluate(setup(entry=100, stop=96), acct(buying_power=5_000.0), NOW, 120, CFG)
    assert d.approved
    assert d.shares == 50
    assert d.sizing["binding_constraint"] == "buying_power"
    assert "caps size" in check(d, "buying_power").detail


def test_effective_buying_power_preferred():
    d = evaluate(setup(entry=100, stop=96), acct(buying_power=400_000.0, effective_buying_power=3_000.0), NOW, 120, CFG)
    assert d.shares == 30
    assert d.sizing["buying_power_source"] == "effective_buying_power"


def test_no_buying_power_blocks():
    d = evaluate(setup(), acct(buying_power=50.0), NOW, 120, CFG)
    assert not d.approved and d.shares == 0
    assert {"buying_power", "min_shares"} <= failed(d)


def test_position_value_cap_blocks_expensive_stock():
    d = evaluate(setup(entry=30_000, stop=29_900, target=30_200), acct(), NOW, 120, CFG)
    assert not d.approved
    assert "position_value_cap" in failed(d)


def test_daily_loss_limit_blocks():
    d = evaluate(setup(), acct(realized_pnl_today=-2_000.0, last_equity=100_000.0), NOW, 120, CFG)
    assert not d.approved
    assert failed(d) == {"daily_loss_limit"}
    assert d.shares == 0


def test_daily_loss_just_under_limit_passes():
    d = evaluate(setup(), acct(realized_pnl_today=-1_999.0), NOW, 120, CFG)
    assert d.approved


def test_max_open_positions_blocks():
    d = evaluate(setup(), acct(open_positions=["MSFT", "NVDA", "AMD"]), NOW, 120, CFG)
    assert failed(d) == {"max_open_positions"}


def test_existing_position_blocks():
    d = evaluate(setup(), acct(open_positions=["aapl"]), NOW, 120, CFG)
    assert failed(d) == {"no_existing_exposure"}
    assert "open position" in check(d, "no_existing_exposure").detail


def test_pending_proposal_blocks():
    d = evaluate(setup(), acct(pending_proposal_symbols=["AAPL"]), NOW, 120, CFG)
    assert failed(d) == {"no_existing_exposure"}
    assert "pending proposal" in check(d, "no_existing_exposure").detail


def test_too_close_to_close_blocks():
    assert failed(evaluate(setup(), acct(), NOW, 14.9, CFG)) == {"time_to_close"}
    assert evaluate(setup(), acct(), NOW, 15, CFG).approved


def test_market_closed_blocks():
    d = evaluate(setup(), acct(), NOW, None, CFG)
    assert failed(d) == {"time_to_close"}


def test_zero_stop_distance_blocks():
    d = evaluate(setup(entry=100, stop=100), acct(), NOW, 120, CFG)
    assert "min_shares" in failed(d)
    assert "zero" in check(d, "min_shares").detail


def test_tiny_account_cannot_afford_one_risk_unit():
    # $1,000 x 0.5% = $5 risk, risk/share $10 -> 0 shares
    d = evaluate(setup(entry=100, stop=90, target=120), acct(equity=1_000.0), NOW, 120, CFG)
    assert failed(d) == {"min_shares"}


def test_trading_blocked():
    d = evaluate(setup(), acct(trading_blocked=True), NOW, 120, CFG)
    assert failed(d) == {"account_tradable"}


def test_short_needs_shorting_enabled():
    d = evaluate(setup(side="short", entry=50, stop=52, target=46), acct(shorting_enabled=False), NOW, 120, CFG)
    assert failed(d) == {"shorting_enabled"}
    # longs don't get the check at all
    assert all(c.name != "shorting_enabled" for c in evaluate(setup(), acct(), NOW, 120, CFG).checks)


def test_all_reasons_reported_together():
    d = evaluate(
        setup(),
        acct(realized_pnl_today=-5_000.0, open_positions=["AAPL", "B", "C"]),
        NOW,
        5,
        CFG,
    )
    assert {"daily_loss_limit", "max_open_positions", "no_existing_exposure", "time_to_close"} <= failed(d)
    assert len(d.block_reasons) == len(failed(d))


def test_to_dict_is_plain():
    import json

    d = evaluate(setup(), acct(), NOW, 120, CFG).to_dict()
    assert json.loads(json.dumps(d)) == d
    assert {"name", "passed", "value", "threshold", "detail"} == set(d["checks"][0])


def test_config_from_settings():
    from daytrader.config import Settings

    s = Settings(account_risk_per_trade_pct=1.0, max_open_positions=5, _env_file=None)
    c = RiskConfig.from_settings(s)
    assert c.risk_per_trade_pct == 1.0 and c.max_open_positions == 5
    assert c.no_entry_minutes_before_close == 15 and c.max_position_pct == 25.0


def test_alpaca_adapter_maps_fields():
    account = SimpleNamespace(
        equity="101000",
        last_equity="100000",
        buying_power="400000",
        effective_buying_power="350000",
        daytrading_buying_power=None,
        regt_buying_power="200000",
        intraday_adjustments="0",
        trading_blocked=False,
        account_blocked=False,
        trade_suspended_by_user=False,
        shorting_enabled=True,
    )
    client = SimpleNamespace(
        get_account=lambda: account,
        get_all_positions=lambda: [SimpleNamespace(symbol="MSFT")],
    )
    a = account_state_from_alpaca(["NVDA"], client=client)
    assert a.equity == 101_000.0
    assert a.realized_pnl_today == pytest.approx(1_000.0)
    assert a.open_positions == ["MSFT"]
    assert a.pending_proposal_symbols == ["NVDA"]
    assert a.usable_buying_power == 350_000.0
    assert a.daytrading_buying_power is None
    assert not a.trading_blocked


def test_alpaca_adapter_blocked_flags():
    account = SimpleNamespace(equity="1000", buying_power="1000", account_blocked=True)
    client = SimpleNamespace(get_account=lambda: account, get_all_positions=lambda: [])
    a = account_state_from_alpaca(client=client)
    assert a.trading_blocked
    assert a.effective_buying_power is None and a.usable_buying_power == 1000.0
