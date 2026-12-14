from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=(".env", ".env.local"), extra="ignore")

    # Direct (unpooled) Neon endpoint: asyncpg's prepared statements don't survive PgBouncer.
    database_url: str = Field(validation_alias="DATABASE_URL_UNPOOLED")


@lru_cache
def get_settings() -> Settings:
    return Settings()
