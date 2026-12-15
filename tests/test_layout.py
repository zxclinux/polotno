from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.templates import initials
from tests.helpers import finish_onboarding, new_email, sign_up


def test_initials() -> None:
    assert initials("Дмитро Корольчук") == "ДК"
    assert initials("дмитро") == "Д"
    assert initials("  анна  марія  коваль ") == "АМ"


async def home_page(client: AsyncClient, session: AsyncSession, name: str) -> str:
    email = new_email()
    await sign_up(client, email, name=name)
    await finish_onboarding(session, email)
    response = await client.get("/catalog")
    assert response.status_code == 200
    return response.text


async def test_header_shows_name_avatar_and_logout(
    client: AsyncClient, session: AsyncSession
) -> None:
    page = await home_page(client, session, "Оксана Пчілка")

    assert "Оксана Пчілка" in page
    assert ">ОП<" in page
    assert 'action="/logout"' in page


async def test_tabbar_has_four_sections(client: AsyncClient, session: AsyncSession) -> None:
    page = await home_page(client, session, "Анна")

    tabbar = page[page.index('<nav class="tabbar"') :]
    tabbar = tabbar[: tabbar.index("</nav>")]
    assert tabbar.count("href=") == 4


async def test_logo_mark_and_favicon(client: AsyncClient) -> None:
    response = await client.get("/login")

    assert 'rel="icon"' in response.text
    assert "/static/img/star.svg" in response.text
    assert ">Polotno<" in response.text
    assert (await client.get("/static/img/star.svg")).status_code == 200


async def test_every_header_page_closes_open_menus(
    client: AsyncClient, session: AsyncSession
) -> None:
    page = await home_page(client, session, "Анна")

    assert "/static/js/site.js" in page
    assert "Unbounded" in page
    assert (await client.get("/static/js/site.js")).status_code == 200
