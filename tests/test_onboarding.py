from httpx import AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.features.auth.models import Profile, User
from tests.helpers import join, new_email, sign_up


async def answers_of(session: AsyncSession, email: str) -> list[str] | None:
    answers = await session.scalar(
        select(Profile.taste_answers)
        .join(User, User.id == Profile.user_id)
        .where(User.email == email)
        .execution_options(populate_existing=True)
    )
    return answers


async def test_onboarding_saves_answers_and_opens_catalog(
    client: AsyncClient, session: AsyncSession
) -> None:
    email = new_email()
    await sign_up(client, email)

    response = await client.post("/onboarding", data={"answers": ["moods:dark", "genres:portrait"]})

    assert response.status_code == 303
    assert response.headers["location"] == "/catalog"
    assert await answers_of(session, email) == ["genres:portrait", "moods:dark"]
    assert (await client.get("/catalog")).status_code == 200


async def test_unknown_and_duplicate_keys_are_dropped(
    client: AsyncClient, session: AsyncSession
) -> None:
    email = new_email()
    await sign_up(client, email)

    await client.post(
        "/onboarding", data={"answers": ["evil", "genres:portrait", "genres:portrait"]}
    )

    assert await answers_of(session, email) == ["genres:portrait"]


async def test_empty_submit_clears_saved_answers(
    client: AsyncClient, session: AsyncSession
) -> None:
    email = new_email()
    await sign_up(client, email)
    await client.post("/onboarding", data={"answers": ["genres:portrait"]})

    response = await client.post("/onboarding", data={})

    assert response.status_code == 303
    assert await answers_of(session, email) == []


async def test_skip_keeps_saved_answers(client: AsyncClient, session: AsyncSession) -> None:
    email = new_email()
    await sign_up(client, email)
    await client.post("/onboarding", data={"answers": ["genres:portrait"]})

    await client.post("/onboarding/skip")

    assert await answers_of(session, email) == ["genres:portrait"]


async def test_onboarding_prefills_saved_answers(client: AsyncClient) -> None:
    await sign_up(client)
    await client.post("/onboarding", data={"answers": ["genres:portrait"]})

    page = await client.get("/onboarding")

    assert 'value="genres:portrait" checked' in page.text
    assert 'value="genres:landscape" checked' not in page.text
    assert page.text.count('type="checkbox"') == 28


async def test_account_menu_links_preferences(client: AsyncClient) -> None:
    await join(client)

    page = await client.get("/catalog")

    assert 'href="/onboarding"' in page.text
    assert "Мої вподобання" in page.text
