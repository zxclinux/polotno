import os
from collections.abc import AsyncIterator

import pytest
from alembic import command
from alembic.config import Config
from httpx import ASGITransport, AsyncClient
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.ext.asyncio import AsyncSession


class DatabaseUnderTest(BaseSettings):
    model_config = SettingsConfigDict(env_file=(".env", ".env.local"), extra="ignore")

    test_database_url: str


def pytest_configure() -> None:
    # Runs before test modules import `app`, so the engine is built for the Neon `test` branch.
    os.environ["DATABASE_URL_UNPOOLED"] = DatabaseUnderTest().test_database_url


@pytest.fixture(scope="session")
def migrated() -> None:
    command.upgrade(Config("alembic.ini"), "head")


@pytest.fixture(scope="session")
async def client() -> AsyncIterator[AsyncClient]:
    from app.main import app

    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
    ):
        yield client


@pytest.fixture
async def session(migrated: None) -> AsyncIterator[AsyncSession]:
    from app.core.db import SessionFactory

    async with SessionFactory() as session:
        yield session
        await session.rollback()
