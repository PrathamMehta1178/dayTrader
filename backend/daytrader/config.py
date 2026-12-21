from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    alpaca_api_key: str = ""
    alpaca_secret_key: str = ""
    trading_mode: str = "paper"
    live_trading_confirmed: str = "no"

    watchlist: str = "AAPL,MSFT,NVDA,AMD,TSLA,META,AMZN,SPY,QQQ"

    ollama_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:7b"

    smtp_user: str = ""
    smtp_app_password: str = ""
    alert_to: str = ""

    account_risk_per_trade_pct: float = 0.5
    max_daily_loss_pct: float = 2.0
    max_open_positions: int = 3

    cache_dir: Path = BACKEND / "data_cache"

    @property
    def symbols(self) -> list[str]:
        return [s.strip().upper() for s in self.watchlist.split(",") if s.strip()]

    @property
    def is_paper(self) -> bool:
        return not (self.trading_mode == "live" and self.live_trading_confirmed == "yes")


@lru_cache
def get_settings() -> Settings:
    return Settings()
