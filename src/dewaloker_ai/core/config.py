from functools import lru_cache
from typing import Literal

from pydantic import AnyHttpUrl, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_env: Literal["development", "test", "production"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    cors_origins: list[AnyHttpUrl] = []
    # Optional generative feature. Off unless explicitly enabled and a key is present.
    llm_enabled: bool = False
    anthropic_api_key: SecretStr | None = None
    llm_model: str = "claude-haiku-5-5"
    llm_timeout_seconds: float = 30.0

    @property
    def llm_available(self) -> bool:
        key = self.anthropic_api_key
        return self.llm_enabled and key is not None and bool(key.get_secret_value().strip())


@lru_cache
def get_settings() -> Settings:
    return Settings()
