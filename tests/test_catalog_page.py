import random
import re
from uuid import uuid4

import pytest
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from app.features.artworks.models import Artist, Artwork
from tests.helpers import sign_up


@pytest.fixture
async def marker(session: AsyncSession) -> str:
    marker = uuid4().hex[:12]
    artist = Artist(name=f"A {marker}", wikiart_slug=marker, nationality="citizen")
    session.add(artist)
    await session.flush()
    session.add_all(
        [
            Artwork(
                artist_id=artist.id,
                title=f"{marker} краєвид",
                genre="landscape",
                style="Realism",
                year=1880,
                image_n=random.randint(10**8, 2 * 10**9),
                source="wikiart",
            ),
            Artwork(
                artist_id=artist.id, title=f"{marker} портрет", genre="portrait", source="wikiart"
            ),
        ]
    )
    await session.commit()
    return marker


@pytest.fixture
async def member(client: AsyncClient) -> AsyncClient:
    await sign_up(client)
    await client.post("/onboarding/skip")
    return client


async def test_catalog_requires_onboarding(client: AsyncClient) -> None:
    await sign_up(client)

    response = await client.get("/catalog")

    assert response.headers["location"] == "/onboarding"


async def test_catalog_renders_cards_with_thumb_urls(member: AsyncClient, marker: str) -> None:
    response = await member.get("/catalog", params={"q": marker})

    assert response.status_code == 200
    assert "/artworks/thumb/" in response.text
    assert len(re.findall(r'href="/artworks/\d+"', response.text)) == 2
    assert "Знайдено 2 твори" in response.text
