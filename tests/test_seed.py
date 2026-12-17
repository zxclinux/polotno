import pandas as pd
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.features.artworks.models import Artwork
from scripts.seed_artworks import ARTIST_COLUMNS, ARTWORK_COLUMNS, upsert

ARTIST_ID = 9_000_001
ARTWORK_ID = 9_000_001


def frames(title: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    artist = {column: None for column in ARTIST_COLUMNS}
    artist |= {
        "id": ARTIST_ID,
        "name": "Тестова Авторка",
        "wikiart_slug": "test-author-9000001",
        "nationality": "citizen",
        "is_person": True,
    }
    work = {column: None for column in ARTWORK_COLUMNS}
    work |= {"id": ARTWORK_ID, "artist_id": ARTIST_ID, "title": title, "source": "wikiart"}
    return pd.DataFrame([artist]), pd.DataFrame([work])


async def test_upsert_updates_in_place(session: AsyncSession) -> None:
    await upsert(session, *frames("Перша назва"))
    await upsert(session, *frames("Друга назва"))

    count = await session.scalar(
        select(func.count()).select_from(Artwork).where(Artwork.id == ARTWORK_ID)
    )
    stored = await session.get(Artwork, ARTWORK_ID, populate_existing=True)
    assert count == 1
    assert stored is not None
    assert stored.title == "Друга назва"
