from functools import lru_cache

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

# The one place secrets come from: real env vars (Render) win over this file (local dev).
ENV_FILE = ".env.local"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ENV_FILE, extra="ignore", env_ignore_empty=True)

    # Direct (unpooled) Neon endpoint: asyncpg's prepared statements don't survive PgBouncer.
    database_url: SecretStr = Field(validation_alias="DATABASE_URL_UNPOOLED")
    jwt_secret: SecretStr = Field(min_length=32)
    storage_url: str = Field(validation_alias="AWS_ENDPOINT_URL_S3")
    openai_api_key: SecretStr | None = Field(default=None, validation_alias="OPENAI_API_KEY")
    agent_database_url: SecretStr | None = Field(
        default=None, validation_alias="AGENT_DATABASE_URL"
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
