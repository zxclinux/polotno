import random
from uuid import uuid4

import pytest
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from app.features.artworks.models import Artist, Artwork
from tests.helpers import join


@pytest.fixture
async def artwork(session: AsyncSession) -> Artwork:
    marker = uuid4().hex[:12]
    artist = Artist(name=f"A {marker}", wikiart_slug=marker, nationality="citizen")
    session.add(artist)
    await session.flush()
    work = Artwork(
        id=random.randint(10**9, 2 * 10**9),
        artist_id=artist.id,
        title=f"{marker} твір",
        source="wikiart",
    )
    session.add(work)
    await session.commit()
    return work


def url(work: Artwork) -> str:
    return f"/api/artworks/{work.id}/reaction"


async def test_put_reaction_round_trip(client: AsyncClient, artwork: Artwork) -> None:
    await join(client)

    liked = await client.put(url(artwork), json={"value": "like"})
    disliked = await client.put(url(artwork), json={"value": "dislike"})
    cleared = await client.put(url(artwork), json={"value": None})

    assert [r.status_code for r in (liked, disliked, cleared)] == [200, 200, 200]
    assert [r.json() for r in (liked, disliked, cleared)] == [
        {"value": "like", "likes": 1},
        {"value": "dislike", "likes": 0},
        {"value": None, "likes": 0},
    ]


async def test_put_reaction_anonymous_is_401_json(client: AsyncClient, artwork: Artwork) -> None:
    response = await client.put(url(artwork), json={"value": "like"})

    assert response.status_code == 401
    assert response.headers["content-type"] == "application/json"


async def test_put_reaction_missing_artwork_is_404(client: AsyncClient) -> None:
    await join(client)

    response = await client.put("/api/artworks/2100000000/reaction", json={"value": "like"})

    assert response.status_code == 404
    assert response.headers["content-type"] == "application/json"


async def test_catalog_marks_liked_cards(client: AsyncClient, artwork: Artwork) -> None:
    await join(client)
    await client.put(url(artwork), json={"value": "like"})

    page = await client.get("/catalog", params={"q": artwork.title})

    assert f'data-artwork-id="{artwork.id}" data-value="like" aria-pressed="true"' in page.text


async def test_artwork_page_marks_dislike(client: AsyncClient, artwork: Artwork) -> None:
    await join(client)
    await client.put(url(artwork), json={"value": "dislike"})

    page = await client.get(f"/artworks/{artwork.id}")

    assert f'data-artwork-id="{artwork.id}" data-value="dislike" aria-pressed="true"' in page.text
    assert f'data-artwork-id="{artwork.id}" data-value="like" aria-pressed="false"' in page.text


async def test_put_reaction_out_of_range_id_is_404(client: AsyncClient) -> None:
    await join(client)

    response = await client.put(
        "/api/artworks/99999999999999999999/reaction", json={"value": "like"}
    )

    assert response.status_code == 404
