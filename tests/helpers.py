from uuid import uuid4

from httpx import AsyncClient, Response
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.features.auth.models import Profile, User

PASSWORD = "довгий-пароль"


def new_email() -> str:
    return f"{uuid4().hex}@example.com"


async def sign_up(client: AsyncClient, email: str | None = None, name: str = "Анна") -> Response:
    data = {"name": name, "email": email or new_email(), "password": PASSWORD}
    return await client.post("/register", data=data)


async def finish_onboarding(session: AsyncSession, email: str) -> None:
    user_id = select(User.id).where(User.email == email).scalar_subquery()
    await session.execute(
        update(Profile).where(Profile.user_id == user_id).values(onboarding_completed=True)
    )
    await session.commit()


async def join(client: AsyncClient) -> AsyncClient:
    """Signs up and skips onboarding, so catalog pages open."""
    await sign_up(client)
    await client.post("/onboarding/skip")
    return client
