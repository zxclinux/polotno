"""Replace the artists and artworks tables with the raw dataset.

uv run python -m scripts.seed_artworks
"""

import asyncio
from collections.abc import Hashable
from typing import Any

import pandas as pd
from sqlalchemy import delete, insert

from app.core.db import SessionFactory, engine
from app.features.artworks.models import Artist, Artwork
from scripts.dataset import load_artists, load_artworks


def records(frame: pd.DataFrame) -> list[dict[Hashable, Any]]:
    return frame.astype(object).where(frame.notna(), None).to_dict("records")


async def seed() -> None:
    artists = load_artists()
    works = load_artworks(artists)
    async with SessionFactory() as session, session.begin():
        await session.execute(delete(Artwork))
        await session.execute(delete(Artist))
        await session.execute(
            insert(Artist),
            records(
                artists.rename(columns={"qid": "wikidata_qid", "wiki_text": "bio"})[
                    ["id", "name", "wikidata_qid", "wikiart_slug", "nationality", "bio"]
                ]
            ),
        )
        await session.execute(
            insert(Artwork),
            records(
                works.rename(columns={"image_url": "source_image_url"})[
                    [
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
                ]
            ),
        )
    await engine.dispose()
    print(f"Seeded {len(artists)} artists, {len(works)} artworks")


if __name__ == "__main__":
    asyncio.run(seed())
