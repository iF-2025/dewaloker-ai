from functools import lru_cache
from typing import Literal

from pydantic import AnyHttpUrl, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_env: Literal["development", "test", "production"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    cors_origins: list[AnyHttpUrl] = []
    # Optional generative feature. Off unless explicitly enabled and a key is present.
    llm_enabled: bool = False
    gemini_api_key: SecretStr | None = None
    llm_model: str = Field(default="gemini-3.5-flash-lite", pattern=r"^gemini-[a-z0-9][a-z0-9.-]*$")
    llm_timeout_seconds: float = Field(default=30.0, gt=0, le=30)

    @property
    def llm_available(self) -> bool:
        key = self.gemini_api_key
        return self.llm_enabled and key is not None and bool(key.get_secret_value().strip())


@lru_cache
def get_settings() -> Settings:
    return Settings()
