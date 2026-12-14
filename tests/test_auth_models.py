from uuid import uuid4

import pytest
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.features.auth.models import Profile, User


def user(email: str) -> User:
    return User(email=email, name="Анна", password_hash="x" * 60)


async def test_profile_defaults_to_not_onboarded(session: AsyncSession) -> None:
    person = user(f"{uuid4().hex}@example.com")
    session.add(person)
    await session.flush()
    profile = Profile(user_id=person.id)
    session.add(profile)
    await session.flush()
    await session.refresh(profile)

    assert profile.onboarding_completed is False


async def test_email_is_unique(session: AsyncSession) -> None:
    email = f"{uuid4().hex}@example.com"
    session.add_all([user(email), user(email)])

    with pytest.raises(IntegrityError):
        await session.flush()
