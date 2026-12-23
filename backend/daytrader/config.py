from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    alpaca_api_key: str = ""
    alpaca_secret_key: str = ""

    watchlist: str = "AAPL,MSFT,NVDA,AMD,TSLA,META,AMZN,SPY,QQQ"

    ollama_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:7b"

    # Explanations (#18): plain-English rationale per proposal, written off the hot path.
    explain_enabled: bool = True
    explain_timeout_s: float = 120.0  # per Ollama call; CPU-only 7B writes ~4 tokens/s, the first call also loads the model

    smtp_user: str = ""
    smtp_app_password: str = ""
    alert_to: str = ""  # default: SMTP_USER
    smtp_host: str = "smtp.gmail.com"
    smtp_port: int = 587

    # Email alerts (#30, #31). Without SMTP credentials every email is written to
    # outbox_dir as .eml + .html instead of being sent.
    notify_enabled: bool = True
    notify_events: str = "PROPOSED,FILLED,CLOSED,CANCELLED,EXPIRED"  # statuses that send an email
    notify_shadow: bool = False  # also email SHADOW signals (noisy: shadow mode is the norm)
    notify_rate_limit: int = 8  # emails per window; the overflow goes out as one digest
    notify_rate_window_s: int = 600
    notify_eod_time: str = "16:10"  # ET; end-of-day summary, weekdays with activity
    # how long a new-proposal email waits for the LLM explanation before going out with the
    # template. 0 = right away: on a CPU-only machine the LLM takes 30-60 s of a 5 min TTL.
    notify_explain_wait_s: float = 0.0
    dashboard_url: str = "http://localhost:5173"
    outbox_dir: Path = BACKEND / "outbox"

    account_risk_per_trade_pct: float = 0.5
    max_daily_loss_pct: float = 2.0
    max_open_positions: int = 3
    no_entry_minutes_before_close: int = 15
    max_position_pct: float = 25.0

    # Proposal engine. Strategies named here are enabled for real proposals; every other
    # strategy runs in shadow mode (signals logged, never shown as trades). Default: none,
    # because no strategy has a demonstrated net edge yet (see docs/RESEARCH.md).
    engine_enabled_strategies: str = ""
    engine_daily_budget: int = 3  # max proposals per session (k)
    engine_proposal_ttl_minutes: float = 5.0
    engine_model: str = "latest"  # model version for the model gate; "none" disables the gate
    engine_max_drift_r: float = 0.5  # expire a pending proposal once price runs this many R from entry

    # Symbol-level risk checks (#59).
    risk_block_shorts_under_ssr: bool = True  # SEC Rule 201: block shorts (else only flag them)
    risk_earnings_day: str = "flag"  # "flag" (pass, noted in the trail) or "block"
    # CSV with columns symbol,date (YYYY-MM-DD), one row per earnings date. No reliable free
    # earnings API exists, so dates are maintained by hand; a symbol not in the file is "unknown".
    earnings_file: Path = BACKEND / "earnings_dates.csv"
    halt_stale_seconds: float = 300  # no trade for this long during market hours = suspected halt

    # Approval re-validation (#27).
    approve_max_drift_r: float = 0.25  # refuse (and expire) when price is this many R from entry

    # Paper order execution (#28). Paper account only: there is no setting for real money.
    execution_enabled: bool = True  # False: approving only changes the proposal status
    execution_entry_type: str = "limit"  # "limit" at the proposal entry, or "market"
    execution_time_in_force: str = "day"  # bracket orders allow "day" or "gtc"
    execution_entry_timeout_minutes: float = 15  # cancel an unfilled entry after this long
    execution_sync_seconds: float = 5  # how often order status is polled from Alpaca

    # Dashboard login (#23). Unset: no auth, local clients only, and `serve` refuses to bind
    # beyond localhost. SESSION_SECRET keeps sessions valid across restarts (default: random
    # per process).
    dashboard_password: str = ""
    session_secret: str = ""
    session_hours: float = 12.0

    # End-of-day flatten (#33) and broker reconciliation (#32). Times count back from the
    # close on Alpaca's market clock, so half days (13:00 close) move with it.
    eod_flatten_enabled: bool = True
    eod_flatten_minutes_before_close: float = 5  # 15:55 ET (12:55 on a half day)
    eod_approval_cutoff_minutes_before_close: float = 10  # 15:50 ET: approvals refused after this
    eod_check_seconds: float = 15  # how often the flatten clock is checked
    reconcile_seconds: float = 60  # DB vs Alpaca reconciliation (also once at startup)

    database_url: str = f"sqlite:///{(BACKEND / 'daytrader.db').as_posix()}"

    cache_dir: Path = BACKEND / "data_cache"

    @property
    def symbols(self) -> list[str]:
        return [s.strip().upper() for s in self.watchlist.split(",") if s.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
