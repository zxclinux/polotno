from uuid import uuid4

import pytest
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.features.auth.models import User


def user(email: str) -> User:
    return User(email=email, name="Анна", password_hash="x" * 60)


async def test_email_is_unique(session: AsyncSession) -> None:
    email = f"{uuid4().hex}@example.com"
    session.add_all([user(email), user(email)])

    with pytest.raises(IntegrityError):
        await session.flush()
