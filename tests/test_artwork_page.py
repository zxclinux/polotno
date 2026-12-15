import random
from uuid import uuid4

import pytest
from httpx import AsyncClient
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.features.artworks.models import Artist, Artwork, Interaction
from tests.helpers import join


async def add_work(
    session: AsyncSession, artist: Artist, title: str, genre: str | None = None
) -> Artwork:
    work = Artwork(
        id=random.randint(10**9, 2 * 10**9),
        artist_id=artist.id,
        title=title,
        genre=genre,
        source="wikiart",
    )
    session.add(work)
    await session.commit()
    return work


async def add_artist(session: AsyncSession, **fields: object) -> Artist:
    marker = uuid4().hex[:12]
    artist = Artist(name=f"A {marker}", wikiart_slug=marker, nationality="citizen", **fields)
    session.add(artist)
    await session.commit()
    return artist


@pytest.fixture
async def member(client: AsyncClient) -> AsyncClient:
    return await join(client)


async def test_artwork_page_renders_and_records_view(
    member: AsyncClient, session: AsyncSession
) -> None:
    work = await add_work(session, await add_artist(session), "Краєвид з вербами", "landscape")

    response = await member.get(f"/artworks/{work.id}")

    views = await session.scalar(
        select(func.count()).where(Interaction.artwork_id == work.id, Interaction.kind == "view")
    )
    assert response.status_code == 200
    assert "Краєвид з вербами" in response.text
    assert "Пейзаж" in response.text
    assert views == 1


@pytest.mark.parametrize(
    "path",
    [
        "/artworks/2000000000",
        "/artworks/abc",
        "/artworks/2147483648",
        "/artworks/99999999999999999999",
    ],
)
async def test_missing_and_non_numeric_id_are_404_pages(member: AsyncClient, path: str) -> None:
    response = await member.get(path)

    assert response.status_code == 404
    assert response.headers["content-type"].startswith("text/html")
    assert "Сторінку не знайдено" in response.text


async def test_biography_tab_for_non_person(member: AsyncClient, session: AsyncSession) -> None:
    artist = await add_artist(
        session, is_person=False, birth_year=1777, bio="Творчий дует із Києва."
    )
    work = await add_work(session, artist, "Спільна робота")

    response = await member.get(f"/artworks/{work.id}")

    assert "Про автора" in response.text
    assert "Творчий дует із Києва." in response.text
    assert "1777" not in response.text


async def test_artwork_without_embedding_shows_same_artist(
    member: AsyncClient, session: AsyncSession
) -> None:
    artist = await add_artist(session)
    work = await add_work(session, artist, "Перший")
    sibling = await add_work(session, artist, "Другий")

    response = await member.get(f"/artworks/{work.id}")

    similar = response.text[response.text.index("Схожі твори") :]
    assert f'href="/artworks/{sibling.id}"' in similar
    assert f'href="/artworks/{work.id}"' not in similar


async def test_like_and_dislike_sit_next_to_the_title(
    member: AsyncClient, session: AsyncSession
) -> None:
    work = await add_work(session, await add_artist(session), "Вечір")

    page = (await member.get(f"/artworks/{work.id}")).text

    head = page[page.index('class="d-head"') : page.index('class="detail"')]
    assert 'data-value="like"' in head
    assert 'data-value="dislike"' in head
