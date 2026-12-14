from httpx import AsyncClient
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.features.auth.models import Profile, User
from tests.helpers import new_email, sign_up


async def finish_onboarding(session: AsyncSession, email: str) -> None:
    user_id = select(User.id).where(User.email == email).scalar_subquery()
    await session.execute(
        update(Profile).where(Profile.user_id == user_id).values(onboarding_completed=True)
    )
    await session.commit()


async def test_home_redirects_anonymous_to_login(client: AsyncClient) -> None:
    response = await client.get("/")

    assert response.status_code == 303
    assert response.headers["location"] == "/login"


async def test_home_redirects_new_user_to_onboarding(client: AsyncClient) -> None:
    await sign_up(client)

    response = await client.get("/")

    assert response.status_code == 303
    assert response.headers["location"] == "/onboarding"


async def test_home_renders_for_onboarded_user(client: AsyncClient, session: AsyncSession) -> None:
    email = new_email()
    await sign_up(client, email)
    await finish_onboarding(session, email)

    response = await client.get("/")

    assert response.status_code == 200


async def test_onboarding_requires_login(client: AsyncClient) -> None:
    response = await client.get("/onboarding")

    assert response.status_code == 303
    assert response.headers["location"] == "/login"


async def test_onboarding_renders_for_user(client: AsyncClient) -> None:
    await sign_up(client)

    response = await client.get("/onboarding")

    assert response.status_code == 200
    assert "Опитувальник з'явиться скоро" in response.text


async def test_expired_access_is_refreshed_transparently(client: AsyncClient) -> None:
    await sign_up(client)
    old_refresh = client.cookies["refresh_token"]
    client.cookies.delete("access_token")

    response = await client.get("/onboarding")

    assert response.status_code == 200
    assert "access_token" in response.cookies
    assert response.cookies["refresh_token"] != old_refresh


async def test_logout_with_expired_access_stays_logged_out(client: AsyncClient) -> None:
    await sign_up(client)
    client.cookies.delete("access_token")

    response = await client.post("/logout")

    assert all("max-age=0" in c.lower() for c in response.headers.get_list("set-cookie"))
    follow_up = await client.get("/")
    assert follow_up.headers["location"] == "/login"


async def test_auth_refresh_endpoint(client: AsyncClient) -> None:
    await sign_up(client)

    refreshed = await client.post("/auth/refresh")
    client.cookies.clear()
    anonymous = await client.post("/auth/refresh")

    assert refreshed.status_code == 200
    assert "refresh_token" in refreshed.cookies
    assert anonymous.status_code == 401


async def test_logged_in_user_skips_auth_pages(client: AsyncClient) -> None:
    await sign_up(client)

    login = await client.get("/login")
    register = await client.get("/register")

    assert login.status_code == register.status_code == 303
    assert login.headers["location"] == register.headers["location"] == "/"
