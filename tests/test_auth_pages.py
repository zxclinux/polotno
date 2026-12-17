import pytest
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from app.features.auth.exceptions import InvalidRefreshTokenError
from app.features.auth.service import rotate_session
from tests.helpers import new_email, sign_up


async def test_register_sets_secure_cookies_and_redirects(client: AsyncClient) -> None:
    response = await sign_up(client)

    assert response.status_code == 303
    assert response.headers["location"] == "/onboarding"
    cookies = response.headers.get_list("set-cookie")
    assert {cookie.split("=")[0] for cookie in cookies} == {"access_token", "refresh_token"}
    for cookie in cookies:
        assert "httponly" in cookie.lower()
        assert "secure" in cookie.lower()
        assert "samesite=lax" in cookie.lower()


async def test_register_duplicate_email_is_409(client: AsyncClient) -> None:
    email = new_email()
    await sign_up(client, email)

    response = await sign_up(client, email.upper())

    assert response.status_code == 409
    assert "Ця пошта вже зареєстрована" in response.text
    assert "409" not in response.text


async def test_register_rejects_password_over_72_bytes(client: AsyncClient) -> None:
    data = {"name": "Анна", "email": new_email(), "password": "ї" * 40}

    response = await client.post("/register", data=data)

    assert response.status_code == 422
    assert "Пароль задовгий" in response.text


async def test_login_wrong_password_is_401(client: AsyncClient) -> None:
    email = new_email()
    await sign_up(client, email)
    client.cookies.clear()

    response = await client.post("/login", data={"email": email, "password": "не-той"})

    assert response.status_code == 401
    assert '<p class="field-error" id="password-error" role="alert">Невірний пароль</p>' in (
        response.text
    )


async def test_logout_revokes_session(client: AsyncClient, session: AsyncSession) -> None:
    await sign_up(client)
    refresh = client.cookies["refresh_token"]

    response = await client.post("/logout")

    assert response.status_code == 303
    assert response.headers["location"] == "/login"
    assert "refresh_token" not in client.cookies
    assert "access_token" not in client.cookies
    with pytest.raises(InvalidRefreshTokenError):
        await rotate_session(session, refresh)
