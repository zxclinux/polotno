import re
from uuid import uuid4

import pytest
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from app.features.artworks.models import Artist, Artwork
from app.features.artworks.service import like_counts, set_reaction
from app.features.auth.models import Profile, User
from tests.helpers import join, new_email


async def someone(session: AsyncSession) -> int:
    user = User(email=new_email(), name="Інша", password_hash="x" * 60, profile=Profile())
    session.add(user)
    await session.flush()
    return user.id


@pytest.fixture
async def works(session: AsyncSession) -> list[Artwork]:
    marker = uuid4().hex[:12]
    artist = Artist(name=f"L {marker}", wikiart_slug=marker, nationality="citizen")
    session.add(artist)
    await session.flush()
    created = [
        Artwork(artist_id=artist.id, title=f"{marker} твір {i}", source="wikiart") for i in range(2)
    ]
    session.add_all(created)
    await session.commit()
    return created


def counter(html: str, artwork_id: int) -> str:
    match = re.search(
        rf'<span class="c-likes" data-likes-for="{artwork_id}"[^>]*>.*?</span></span>', html, re.S
    )
    assert match is not None
    return match.group(0)


async def test_like_counts_counts_only_likes(session: AsyncSession, works: list[Artwork]) -> None:
    liked, other = works
    for value in ("like", "like", "dislike"):
        await set_reaction(session, await someone(session), liked.id, value)
    await set_reaction(session, await someone(session), other.id, "dislike")

    assert await like_counts(session, [liked.id, other.id]) == {liked.id: 2}


async def test_reaction_returns_like_count(
    client: AsyncClient, session: AsyncSession, works: list[Artwork]
) -> None:
    await set_reaction(session, await someone(session), works[0].id, "like")
    await session.commit()
    await join(client)
    url = f"/api/artworks/{works[0].id}/reaction"

    liked = (await client.put(url, json={"value": "like"})).json()
    disliked = (await client.put(url, json={"value": "dislike"})).json()
    cleared = (await client.put(url, json={"value": None})).json()

    assert [liked["likes"], disliked["likes"], cleared["likes"]] == [2, 1, 1]


async def test_card_shows_like_count_from_others(
    client: AsyncClient, session: AsyncSession, works: list[Artwork]
) -> None:
    liked, plain = works
    await set_reaction(session, await someone(session), liked.id, "like")
    await session.commit()
    await join(client)

    page = (await client.get("/catalog", params={"q": liked.title.split()[0]})).text

    assert "hidden" not in counter(page, liked.id).split(">")[0]
    assert '<span class="n">1</span>' in counter(page, liked.id)
    assert '<span class="visually-hidden">Подобається: </span>' in counter(page, liked.id)
    assert "aria-label" not in counter(page, liked.id)
    assert "hidden" in counter(page, plain.id).split(">")[0]


async def test_artwork_button_shows_like_count(
    client: AsyncClient, session: AsyncSession, works: list[Artwork]
) -> None:
    for _ in range(3):
        await set_reaction(session, await someone(session), works[0].id, "like")
    await session.commit()
    await join(client)

    page = (await client.get(f"/artworks/{works[0].id}")).text

    button = re.search(r'<button[^>]*data-value="like"[^>]*>.*?</button>', page, re.S)
    assert button is not None
    assert 'aria-describedby="like-count"' in button.group(0)
    assert re.search(
        r'<span class="d-count" data-likes-for="\d+"[^>]*aria-hidden="true"', button.group(0)
    )
    assert re.search(
        rf'<span id="like-count" class="visually-hidden" data-likes-for="{works[0].id}">'
        r'Подобається людям: <span class="n">3</span>',
        page,
    )


async def test_card_has_one_like_next_to_its_description(
    client: AsyncClient, works: list[Artwork]
) -> None:
    await join(client)

    page = (await client.get("/catalog", params={"q": works[0].title.split()[0]})).text

    card = re.search(
        r'<article class="card"[^>]*>(?:(?!</article>).)*'
        rf'data-likes-for="{works[0].id}".*?</article>',
        page,
        re.S,
    )
    assert card is not None
    meta = card.group(0)[card.group(0).index('class="c-meta"') :]
    assert card.group(0).count('data-value="like"') == 1
    assert 'data-value="like"' in meta
