from starlette.responses import Response

from app.core.security import ACCESS_TTL, REFRESH_TTL
from app.features.auth.service import SessionTokens

ACCESS_COOKIE = "access_token"
REFRESH_COOKIE = "refresh_token"


def set_session_cookies(response: Response, tokens: SessionTokens) -> None:
    for name, value, ttl in (
        (ACCESS_COOKIE, tokens.access, ACCESS_TTL),
        (REFRESH_COOKIE, tokens.refresh, REFRESH_TTL),
    ):
        response.set_cookie(
            name,
            value,
            max_age=int(ttl.total_seconds()),
            httponly=True,
            secure=True,
            samesite="lax",
        )


def clear_session_cookies(response: Response) -> None:
    for name in (ACCESS_COOKIE, REFRESH_COOKIE):
        response.delete_cookie(name, httponly=True, secure=True, samesite="lax")
