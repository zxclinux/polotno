import os
import random
import sys
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import TYPE_CHECKING

import pytest
from alembic import command
from alembic.config import Config
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncSession, create_async_engine

from app.core.config import ENV_FILE, get_settings

if TYPE_CHECKING:
    from app.features.artworks.models import Artist, Artwork


class DatabaseUnderTest(BaseSettings):
    model_config = SettingsConfigDict(env_file=ENV_FILE, extra="ignore")

    test_database_url: SecretStr
    test_agent_database_url: SecretStr


def pytest_configure() -> None:
    # Runs before test modules import `app`, so the engine is built for the Neon `test` branch.
    if "app.core.db" in sys.modules:
        raise RuntimeError("app.core.db was imported before tests switched to TEST_DATABASE_URL")
    database = DatabaseUnderTest()
    os.environ["DATABASE_URL_UNPOOLED"] = database.test_database_url.get_secret_value()
    os.environ["AGENT_DATABASE_URL"] = database.test_agent_database_url.get_secret_value()
    # Tests never call OpenAI: the generator gets a fake model, or none at all.
    get_settings().openai_api_key = None


@pytest.fixture(scope="session")
def migrated() -> None:
    from sqlalchemy import make_url

    from app.core.db import engine

    expected = make_url(DatabaseUnderTest().test_database_url.get_secret_value())
    if (engine.url.host, engine.url.database) != (expected.host, expected.database):
        raise RuntimeError("refusing to migrate: the engine is not on TEST_DATABASE_URL")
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


CYRILLIC = "абвгдежзиклмнопрстуф"


def word(length: int = 7) -> str:
    return "".join(random.choice(CYRILLIC) for _ in range(length))


@dataclass
class Catalog:
    artists: list["Artist"]
    works: list["Artwork"]


@pytest.fixture
async def catalog(session: AsyncSession) -> AsyncIterator[Catalog]:
    from sqlalchemy import delete

    from app.features.artworks.models import Artist, Artwork

    artists = [
        Artist(
            name=f"Painter {word()}",
            name_uk=f"{word().capitalize()} Ко{word()}о",
            wikiart_slug=word(12),
            nationality="citizen",
        )
        for _ in range(5)
    ]
    session.add_all(artists)
    await session.flush()
    styles = ["Romanticism", "Realism", "Impressionism", "Cubism", "Expressionism"]
    works = [
        Artwork(
            id=random.randint(10**9, 2 * 10**9),
            artist_id=artist.id,
            title=f"Твір {word()}",
            style=styles[n],
            genre="landscape",
            year=1850 + 40 * n,
            image_n=random.randint(10**9, 2 * 10**9),
            source="wikiart",
        )
        for n, artist in enumerate(artists)
    ]
    session.add_all(works)
    await session.commit()
    yield Catalog(artists, works)
    await session.execute(delete(Artwork).where(Artwork.id.in_([w.id for w in works])))
    await session.execute(delete(Artist).where(Artist.id.in_([a.id for a in artists])))
    await session.commit()
