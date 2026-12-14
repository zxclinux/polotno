import pandas as pd
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.features.artworks.models import Artist, Artwork
from scripts.dataset import load_artists, load_artworks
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


def test_qid_title_becomes_untitled() -> None:
    works = load_artworks(load_artists())

    assert not works["title"].str.fullmatch(r"Q\d+").any()
    assert (works["title"] == "Без назви").sum() >= 181
    assert (works["title"] == "Untitled").any()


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


def test_display_name_prefers_ukrainian() -> None:
    assert Artist(name="Maria Primachenko", name_uk="Марія Примаченко").display_name == (
        "Марія Примаченко"
    )
    assert Artist(name="EtchingRoom1", name_uk=None).display_name == "EtchingRoom1"
