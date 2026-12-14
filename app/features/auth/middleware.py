from contextlib import suppress

from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import Response

from app.core.db import SessionFactory
from app.core.exceptions import InvalidTokenError
from app.core.security import decode_access_token
from app.features.auth.cookies import ACCESS_COOKIE, REFRESH_COOKIE, set_session_cookies
from app.features.auth.exceptions import InvalidRefreshTokenError
from app.features.auth.service import SessionTokens, rotate_session

# No session work here: static files and the keepalive need none; /logout and /auth/refresh
# handle the refresh cookie themselves, and rotating first would hand logout fresh cookies.
SKIPPED_PREFIXES = ("/static", "/healthz", "/logout", "/auth/refresh")


class SessionMiddleware(BaseHTTPMiddleware):
    """Puts the signed-in user's id on `request.state.user_id`, renewing an expired access token."""

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        request.state.user_id = None
        if request.url.path.startswith(SKIPPED_PREFIXES):
            return await call_next(request)

        rotated: SessionTokens | None = None
        access = request.cookies.get(ACCESS_COOKIE)
        refresh = request.cookies.get(REFRESH_COOKIE)
        if access is not None:
            with suppress(InvalidTokenError):
                request.state.user_id = decode_access_token(access)
        if request.state.user_id is None and refresh is not None:
            async with SessionFactory() as session:
                with suppress(InvalidRefreshTokenError):
                    request.state.user_id, rotated = await rotate_session(session, refresh)

        response = await call_next(request)
        if rotated is not None:
            set_session_cookies(response, rotated)
        return response
