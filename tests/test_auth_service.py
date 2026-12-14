from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.security import decode_refresh_token
from app.features.auth.exceptions import (
    AccountNotFoundError,
    EmailTakenError,
    InvalidCredentialsError,
    InvalidRefreshTokenError,
)
from app.features.auth.models import RefreshToken, User
from app.features.auth.schemas import LoginForm, RegisterForm
from app.features.auth.service import (
    authenticate,
    end_session,
    get_user,
    register,
    rotate_session,
    start_session,
)

PASSWORD = "довгий-пароль"


def new_email() -> str:
    return f"{uuid4().hex}@example.com"


async def registered(session: AsyncSession, email: str | None = None) -> User:
    form = RegisterForm(name="Анна", email=email or new_email(), password=PASSWORD)
    return await register(session, form)


async def token_row(session: AsyncSession, refresh: str) -> RefreshToken:
    row = await session.get(RefreshToken, decode_refresh_token(refresh).jti)
    assert row is not None
    await session.refresh(row)
    return row


async def test_register_creates_not_onboarded_profile(session: AsyncSession) -> None:
    user = await registered(session)

    stored = await get_user(session, user.id)

    assert stored is not None
    assert stored.profile.onboarding_completed is False


async def test_register_same_email_other_case_raises(session: AsyncSession) -> None:
    local = uuid4().hex
    await registered(session, f"{local.upper()}@Example.com")

    with pytest.raises(EmailTakenError):
        await registered(session, f" {local}@example.com ")


async def test_authenticate_accepts_mixed_case_email(session: AsyncSession) -> None:
    user = await registered(session)

    found = await authenticate(session, LoginForm(email=user.email.upper(), password=PASSWORD))

    assert found.id == user.id


async def test_authenticate_wrong_password_raises(session: AsyncSession) -> None:
    user = await registered(session)

    with pytest.raises(InvalidCredentialsError):
        await authenticate(session, LoginForm(email=user.email, password="не-той-пароль"))


async def test_authenticate_unknown_email_raises(session: AsyncSession) -> None:
    with pytest.raises(AccountNotFoundError):
        await authenticate(session, LoginForm(email=new_email(), password=PASSWORD))


async def test_rotate_returns_new_pair_and_revokes_old(session: AsyncSession) -> None:
    user = await registered(session)
    tokens = await start_session(session, user.id)

    user_id, rotated = await rotate_session(session, tokens.refresh)

    assert user_id == user.id
    assert rotated.refresh != tokens.refresh
    assert (await token_row(session, tokens.refresh)).revoked_at is not None
    assert (await token_row(session, rotated.refresh)).revoked_at is None


async def test_reuse_within_grace_does_not_revoke_others(session: AsyncSession) -> None:
    user = await registered(session)
    tokens = await start_session(session, user.id)
    _, rotated = await rotate_session(session, tokens.refresh)

    with pytest.raises(InvalidRefreshTokenError):
        await rotate_session(session, tokens.refresh)

    assert (await token_row(session, rotated.refresh)).revoked_at is None


async def test_reuse_after_grace_revokes_all(session: AsyncSession) -> None:
    user = await registered(session)
    tokens = await start_session(session, user.id)
    _, rotated = await rotate_session(session, tokens.refresh)
    await session.execute(
        update(RefreshToken)
        .where(RefreshToken.jti == decode_refresh_token(tokens.refresh).jti)
        .values(revoked_at=datetime.now(UTC) - timedelta(seconds=31))
    )
    await session.commit()

    with pytest.raises(InvalidRefreshTokenError):
        await rotate_session(session, tokens.refresh)

    active = await session.scalars(
        select(RefreshToken).where(
            RefreshToken.user_id == user.id, RefreshToken.revoked_at.is_(None)
        )
    )
    assert active.all() == []
    assert (await token_row(session, rotated.refresh)).revoked_at is not None


async def test_end_session_revokes(session: AsyncSession) -> None:
    user = await registered(session)
    tokens = await start_session(session, user.id)

    await end_session(session, tokens.refresh)

    assert (await token_row(session, tokens.refresh)).revoked_at is not None
    with pytest.raises(InvalidRefreshTokenError):
        await rotate_session(session, tokens.refresh)


async def test_expired_refresh_rejected(session: AsyncSession) -> None:
    user = await registered(session)
    tokens = await start_session(session, user.id)
    await session.execute(
        update(RefreshToken)
        .where(RefreshToken.jti == decode_refresh_token(tokens.refresh).jti)
        .values(expires_at=datetime.now(UTC) - timedelta(seconds=1))
    )
    await session.commit()

    with pytest.raises(InvalidRefreshTokenError):
        await rotate_session(session, tokens.refresh)
