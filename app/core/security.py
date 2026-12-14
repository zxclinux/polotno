from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Literal
from uuid import UUID

import bcrypt
import jwt

from app.core.config import get_settings
from app.core.exceptions import InvalidTokenError

ACCESS_TTL = timedelta(minutes=15)
REFRESH_TTL = timedelta(days=30)
ALGORITHM = "HS256"

TokenType = Literal["access", "refresh"]


@dataclass(frozen=True)
class RefreshClaims:
    user_id: int
    jti: UUID


def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()


def verify_password(password: str, password_hash: str) -> bool:
    return bcrypt.checkpw(password.encode(), password_hash.encode())


def _encode(claims: dict[str, Any], token_type: TokenType, ttl: timedelta) -> str:
    now = datetime.now(UTC)
    payload = {**claims, "type": token_type, "iat": now, "exp": now + ttl}
    return jwt.encode(payload, get_settings().jwt_secret.get_secret_value(), algorithm=ALGORITHM)


def _decode(token: str, token_type: TokenType) -> dict[str, Any]:
    try:
        payload: dict[str, Any] = jwt.decode(
            token,
            get_settings().jwt_secret.get_secret_value(),
            algorithms=[ALGORITHM],
            options={"require": ["sub", "type", "exp"]},
        )
    except jwt.PyJWTError as error:
        raise InvalidTokenError from error
    if payload["type"] != token_type:
        raise InvalidTokenError
    return payload


def create_access_token(user_id: int) -> str:
    return _encode({"sub": str(user_id)}, "access", ACCESS_TTL)


def create_refresh_token(user_id: int, jti: UUID) -> str:
    return _encode({"sub": str(user_id), "jti": str(jti)}, "refresh", REFRESH_TTL)


def decode_access_token(token: str) -> int:
    return int(_decode(token, "access")["sub"])


def decode_refresh_token(token: str) -> RefreshClaims:
    payload = _decode(token, "refresh")
    return RefreshClaims(user_id=int(payload["sub"]), jti=UUID(payload["jti"]))
