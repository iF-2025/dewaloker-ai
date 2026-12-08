from functools import lru_cache
from typing import Literal

from pydantic import AnyHttpUrl, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_env: Literal["development", "test", "production"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    cors_origins: list[AnyHttpUrl] = []
    # Optional generative summary. Any OpenAI-compatible chat completions API works.
    generative_enabled: bool = False
    generative_api_url: AnyHttpUrl | None = None
    generative_api_key: SecretStr | None = None
    generative_model: str = ""


@lru_cache
def get_settings() -> Settings:
    return Settings()
