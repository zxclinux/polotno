import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.features.artworks.exceptions import ArtworkNotFoundError
from app.features.artworks.models import Artist, Artwork, Interaction
from app.features.artworks.service import reactions_for, record_view, set_reaction
from app.features.auth.models import Profile, User
from tests.helpers import new_email


async def user_and_artworks(session: AsyncSession, count: int = 2) -> tuple[int, list[int]]:
    user = User(email=new_email(), name="Анна", password_hash="x" * 60, profile=Profile())
    artist = Artist(name=new_email(), wikiart_slug=new_email(), nationality="citizen")
    session.add_all([user, artist])
    await session.flush()
    works = [
        Artwork(artist_id=artist.id, title=f"Твір {i}", source="wikiart") for i in range(count)
    ]
    session.add_all(works)
    await session.flush()
    return user.id, [work.id for work in works]


async def journal(session: AsyncSession, user_id: int) -> list[str]:
    kinds = await session.scalars(
        select(Interaction.kind).where(Interaction.user_id == user_id).order_by(Interaction.id)
    )
    return list(kinds)


async def test_like_then_dislike_then_clear(session: AsyncSession) -> None:
    user_id, (artwork_id, _) = await user_and_artworks(session)

    assert await set_reaction(session, user_id, artwork_id, "like") == "like"
    assert await set_reaction(session, user_id, artwork_id, "dislike") == "dislike"
    assert await set_reaction(session, user_id, artwork_id, None) is None

    assert await reactions_for(session, user_id, [artwork_id]) == {}
    assert await journal(session, user_id) == ["like", "dislike", "clear"]


async def test_repeated_like_is_idempotent(session: AsyncSession) -> None:
    user_id, (artwork_id, _) = await user_and_artworks(session)

    await set_reaction(session, user_id, artwork_id, "like")
    await set_reaction(session, user_id, artwork_id, "like")

    assert await journal(session, user_id) == ["like"]


async def test_reaction_on_missing_artwork_raises(session: AsyncSession) -> None:
    user_id, _ = await user_and_artworks(session)

    with pytest.raises(ArtworkNotFoundError):
        await set_reaction(session, user_id, 2_000_000_000, "like")

    assert await journal(session, user_id) == []


async def test_reactions_for_returns_only_given_ids(session: AsyncSession) -> None:
    user_id, (first, second) = await user_and_artworks(session)
    await set_reaction(session, user_id, first, "like")
    await set_reaction(session, user_id, second, "dislike")

    assert await reactions_for(session, user_id, [first]) == {first: "like"}


async def test_record_view_appends(session: AsyncSession) -> None:
    user_id, (artwork_id, _) = await user_and_artworks(session)

    await record_view(session, user_id, artwork_id)
    await record_view(session, user_id, artwork_id)

    assert await journal(session, user_id) == ["view", "view"]
