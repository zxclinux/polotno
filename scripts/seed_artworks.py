"""Upsert the artists and artworks tables from the raw dataset, keeping ids.

Rows are updated in place, never deleted, so reactions and interactions that point at
artworks survive a reseed.

    uv run python -m scripts.seed_artworks
"""

import asyncio
from collections.abc import Hashable
from typing import Any

import pandas as pd
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.db import SessionFactory, engine
from app.features.artworks.models import Artist, Artwork
from scripts.dataset import load_artists, load_artworks

ARTIST_COLUMNS = [
    "id",
    "name",
    "wikidata_qid",
    "wikiart_slug",
    "nationality",
    "bio",
    "name_uk",
    "birth_year",
    "death_year",
    "birth_place",
    "portrait_file",
    "movements",
    "wikipedia_url",
    "is_person",
]
ARTWORK_COLUMNS = [
    "id",
    "artist_id",
    "title",
    "year",
    "style",
    "genre",
    "source",
    "source_image_url",
    "image_n",
]


def records(frame: pd.DataFrame) -> list[dict[Hashable, Any]]:
    return frame.astype(object).where(frame.notna(), None).to_dict("records")


async def upsert(session: AsyncSession, artists: pd.DataFrame, works: pd.DataFrame) -> None:
    for model, frame, columns in (
        (Artist, artists, ARTIST_COLUMNS),
        (Artwork, works, ARTWORK_COLUMNS),
    ):
        statement = insert(model)
        await session.execute(
            statement.on_conflict_do_update(
                index_elements=["id"],
                set_={column: statement.excluded[column] for column in columns if column != "id"},
            ),
            records(frame[columns]),
        )


async def seed() -> None:
    artists = load_artists()
    works = load_artworks(artists).rename(columns={"image_url": "source_image_url"})
    async with SessionFactory() as session, session.begin():
        await upsert(session, artists, works)
    await engine.dispose()
    print(f"Upserted {len(artists)} artists, {len(works)} artworks")


if __name__ == "__main__":
    asyncio.run(seed())
