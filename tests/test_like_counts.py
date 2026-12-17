from uuid import uuid4

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from app.features.artworks.models import Artist, Artwork
from app.features.artworks.service import like_counts, set_reaction
from app.features.auth.models import Profile, User
from tests.helpers import new_email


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


async def test_like_counts_counts_only_likes(session: AsyncSession, works: list[Artwork]) -> None:
    liked, other = works
    for value in ("like", "like", "dislike"):
        await set_reaction(session, await someone(session), liked.id, value)
    await set_reaction(session, await someone(session), other.id, "dislike")

    assert await like_counts(session, [liked.id, other.id]) == {liked.id: 2}
