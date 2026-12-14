import pytest
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.features.artworks.models import Artist, Artwork


def artist() -> Artist:
    return Artist(name="Марія Примаченко", wikiart_slug="maria-primachenko", nationality="citizen")


async def test_artwork_round_trip(session: AsyncSession) -> None:
    author = artist()
    session.add(author)
    await session.flush()
    session.add(
        Artwork(artist_id=author.id, title="Звір", year=1936, source="wikiart", image_n=4284)
    )
    await session.flush()

    stored = await session.scalar(select(Artwork).where(Artwork.image_n == 4284))

    assert stored is not None
    assert (stored.title, stored.year, stored.artist_id) == ("Звір", 1936, author.id)


async def test_image_number_is_unique(session: AsyncSession) -> None:
    author = artist()
    session.add(author)
    await session.flush()
    session.add_all(
        Artwork(artist_id=author.id, title=title, source="wikiart", image_n=1) for title in "AB"
    )

    with pytest.raises(IntegrityError):
        await session.flush()
