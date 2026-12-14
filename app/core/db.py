from collections.abc import AsyncIterator

from sqlalchemy import URL, make_url
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase

from app.core.config import get_settings


class Base(DeclarativeBase):
    pass


def asyncpg_url(url: str) -> URL:
    """Neon hands out libpq URLs (`sslmode`, `channel_binding`); asyncpg only takes `ssl`."""
    parsed = make_url(url)
    query = {"ssl": parsed.query["sslmode"]} if "sslmode" in parsed.query else {}
    return parsed.set(drivername="postgresql+asyncpg", query=query)


engine = create_async_engine(
    asyncpg_url(get_settings().database_url.get_secret_value()), pool_pre_ping=True
)
SessionFactory = async_sessionmaker(engine, expire_on_commit=False)


async def get_session() -> AsyncIterator[AsyncSession]:
    async with SessionFactory() as session:
        yield session
