from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from uuid import uuid4

from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload
from starlette.concurrency import run_in_threadpool

from app.core.exceptions import InvalidTokenError
from app.core.security import (
    REFRESH_TTL,
    RefreshClaims,
    create_access_token,
    create_refresh_token,
    decode_refresh_token,
    hash_password,
    verify_password,
)
from app.features.auth.exceptions import (
    AccountNotFoundError,
    EmailTakenError,
    InvalidCredentialsError,
    InvalidRefreshTokenError,
)
from app.features.auth.models import Profile, RefreshToken, User
from app.features.auth.schemas import LoginForm, RegisterForm

# A browser can send two requests with the same refresh cookie at once; the loser sees a token
# its twin has just rotated. Only reuse after this window is treated as theft.
REUSE_GRACE = timedelta(seconds=30)


@dataclass(frozen=True)
class SessionTokens:
    access: str
    refresh: str


async def register(session: AsyncSession, form: RegisterForm) -> User:
    password_hash = await run_in_threadpool(hash_password, form.password)
    user = User(email=form.email, name=form.name, password_hash=password_hash, profile=Profile())
    session.add(user)
    try:
        await session.commit()
    except IntegrityError as error:
        await session.rollback()
        raise EmailTakenError from error
    return user


async def authenticate(session: AsyncSession, form: LoginForm) -> User:
    user = await session.scalar(select(User).where(User.email == form.email))
    if user is None:
        raise AccountNotFoundError
    if not await run_in_threadpool(verify_password, form.password, user.password_hash):
        raise InvalidCredentialsError
    return user


async def complete_onboarding(session: AsyncSession, user_id: int) -> None:
    profile = await session.get(Profile, user_id)
    if profile is not None:
        profile.onboarding_completed = True
        await session.commit()


async def get_user(session: AsyncSession, user_id: int) -> User | None:
    return await session.scalar(
        select(User).options(selectinload(User.profile)).where(User.id == user_id)
    )


def _issue(session: AsyncSession, user_id: int) -> SessionTokens:
    jti = uuid4()
    expires_at = datetime.now(UTC) + REFRESH_TTL
    session.add(RefreshToken(jti=jti, user_id=user_id, expires_at=expires_at))
    return SessionTokens(create_access_token(user_id), create_refresh_token(user_id, jti))


async def start_session(session: AsyncSession, user_id: int) -> SessionTokens:
    tokens = _issue(session, user_id)
    await session.commit()
    return tokens


def _refresh_claims(refresh_token: str) -> RefreshClaims:
    try:
        return decode_refresh_token(refresh_token)
    except InvalidTokenError as error:
        raise InvalidRefreshTokenError from error


async def rotate_session(session: AsyncSession, refresh_token: str) -> tuple[int, SessionTokens]:
    claims = _refresh_claims(refresh_token)
    row = await session.get(RefreshToken, claims.jti, with_for_update=True, populate_existing=True)
    now = datetime.now(UTC)
    if row is None or row.user_id != claims.user_id or row.expires_at <= now:
        raise InvalidRefreshTokenError
    if row.revoked_at is not None:
        if now - row.revoked_at > REUSE_GRACE:
            await session.execute(
                update(RefreshToken)
                .where(RefreshToken.user_id == row.user_id, RefreshToken.revoked_at.is_(None))
                .values(revoked_at=now)
            )
            await session.commit()
        raise InvalidRefreshTokenError
    row.revoked_at = now
    tokens = _issue(session, row.user_id)
    await session.commit()
    return row.user_id, tokens


async def end_session(session: AsyncSession, refresh_token: str) -> None:
    try:
        claims = decode_refresh_token(refresh_token)
    except InvalidTokenError:
        return
    row = await session.get(RefreshToken, claims.jti)
    if row is not None and row.revoked_at is None:
        row.revoked_at = datetime.now(UTC)
        await session.commit()
