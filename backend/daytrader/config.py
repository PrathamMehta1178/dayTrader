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

    smtp_user: str = ""
    smtp_app_password: str = ""
    alert_to: str = ""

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

    database_url: str = f"sqlite:///{(BACKEND / 'daytrader.db').as_posix()}"

    cache_dir: Path = BACKEND / "data_cache"

    @property
    def symbols(self) -> list[str]:
        return [s.strip().upper() for s in self.watchlist.split(",") if s.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
