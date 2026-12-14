from datetime import UTC, datetime, timedelta
from uuid import uuid4

import jwt
import pytest
from pydantic import ValidationError

from app.core.config import Settings, get_settings
from app.core.exceptions import InvalidTokenError
from app.core.security import (
    create_access_token,
    create_refresh_token,
    decode_access_token,
    decode_refresh_token,
    hash_password,
    verify_password,
)


def test_password_round_trip() -> None:
    password_hash = hash_password("ти-не-пройдеш")

    assert verify_password("ти-не-пройдеш", password_hash)
    assert not verify_password("інший пароль", password_hash)


def test_access_token_round_trip() -> None:
    assert decode_access_token(create_access_token(7)) == 7


def test_refresh_token_round_trip() -> None:
    jti = uuid4()

    claims = decode_refresh_token(create_refresh_token(7, jti))

    assert (claims.user_id, claims.jti) == (7, jti)


def test_refresh_token_is_not_an_access_token() -> None:
    with pytest.raises(InvalidTokenError):
        decode_access_token(create_refresh_token(7, uuid4()))


def test_access_token_is_not_a_refresh_token() -> None:
    with pytest.raises(InvalidTokenError):
        decode_refresh_token(create_access_token(7))


def test_expired_token_rejected() -> None:
    past = datetime.now(UTC) - timedelta(minutes=1)
    token = jwt.encode(
        {"sub": "7", "type": "access", "iat": past - timedelta(minutes=15), "exp": past},
        get_settings().jwt_secret.get_secret_value(),
        algorithm="HS256",
    )

    with pytest.raises(InvalidTokenError):
        decode_access_token(token)


def test_token_signed_with_other_secret_rejected() -> None:
    token = jwt.encode(
        {"sub": "7", "type": "access", "exp": datetime.now(UTC) + timedelta(minutes=5)},
        "not-the-secret-not-the-secret-not-the-secret",
        algorithm="HS256",
    )

    with pytest.raises(InvalidTokenError):
        decode_access_token(token)


def test_short_jwt_secret_is_rejected_at_startup() -> None:
    with pytest.raises(ValidationError):
        Settings(DATABASE_URL_UNPOOLED="postgresql://x", JWT_SECRET="short")
