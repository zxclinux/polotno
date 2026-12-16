import os
from collections.abc import AsyncIterator

import pytest
from alembic import command
from alembic.config import Config
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncSession, create_async_engine

from app.core.config import ENV_FILE


class DatabaseUnderTest(BaseSettings):
    model_config = SettingsConfigDict(env_file=ENV_FILE, extra="ignore")

    test_database_url: SecretStr
    test_agent_database_url: SecretStr


def pytest_configure() -> None:
    # Runs before test modules import `app`, so the engine is built for the Neon `test` branch.
    test_url = DatabaseUnderTest().test_database_url.get_secret_value()
    os.environ["DATABASE_URL_UNPOOLED"] = test_url


@pytest.fixture(scope="session")
def migrated() -> None:
    command.upgrade(Config("alembic.ini"), "head")


@pytest.fixture(scope="session")
async def started_app(migrated: None) -> AsyncIterator[FastAPI]:
    from app.main import app

    async with app.router.lifespan_context(app):
        yield app


@pytest.fixture
async def client(started_app: FastAPI) -> AsyncIterator[AsyncClient]:
    # https: httpx only sends `Secure` cookies over https. One client per test = own cookie jar.
    transport = ASGITransport(app=started_app)
    async with AsyncClient(transport=transport, base_url="https://test") as client:
        yield client


@pytest.fixture
async def session(migrated: None) -> AsyncIterator[AsyncSession]:
    from app.core.db import SessionFactory

    async with SessionFactory() as session:
        yield session
        await session.rollback()


@pytest.fixture
async def agent_conn(migrated: None) -> AsyncIterator[AsyncConnection]:
    from app.core.db import asyncpg_url

    url = DatabaseUnderTest().test_agent_database_url.get_secret_value()
    engine = create_async_engine(asyncpg_url(url))
    async with engine.connect() as connection:
        yield connection
    await engine.dispose()
