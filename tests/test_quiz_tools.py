import random
from collections.abc import AsyncIterator
from dataclasses import dataclass

import numpy as np
import pytest
from sqlalchemy import delete, text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncSession

from app.features.artworks.models import Artist, Artwork
from app.features.quizzes.tools import find_entities, make_distractors, pick_works
from app.ml.embeddings import Embeddings

CYRILLIC = "абвгдежзиклмнопрстуф"


def word(length: int = 7) -> str:
    return "".join(random.choice(CYRILLIC) for _ in range(length))


@dataclass
class Catalog:
    artists: list[Artist]
    works: list[Artwork]


@pytest.fixture
async def catalog(session: AsyncSession) -> AsyncIterator[Catalog]:
    artists = [
        Artist(
            name=f"Painter {word()}",
            name_uk=f"{word().capitalize()} Ко{word()}о",
            wikiart_slug=word(12),
            nationality="citizen",
        )
        for _ in range(5)
    ]
    session.add_all(artists)
    await session.flush()
    styles = ["Romanticism", "Realism", "Impressionism", "Cubism", "Expressionism"]
    works = [
        Artwork(
            id=random.randint(10**9, 2 * 10**9),
            artist_id=artist.id,
            title=f"Твір {word()}",
            style=styles[n],
            genre="landscape",
            year=1850 + 40 * n,
            image_n=random.randint(10**9, 2 * 10**9),
            source="wikiart",
        )
        for n, artist in enumerate(artists)
    ]
    session.add_all(works)
    await session.commit()
    yield Catalog(artists, works)
    await session.execute(delete(Artwork).where(Artwork.id.in_([w.id for w in works])))
    await session.execute(delete(Artist).where(Artist.id.in_([a.id for a in artists])))
    await session.commit()


async def test_find_entities_matches_ukrainian_style_label_and_artist_uk_name(
    agent_conn: AsyncConnection, catalog: Catalog
) -> None:
    artist = catalog.artists[0]
    inflected = artist.name_uk.split()[1][:-1] + "а"

    by_artist = await find_entities(agent_conn, inflected)
    by_style = await find_entities(agent_conn, "романтизму")

    assert ("artist", str(artist.id)) in {(e.kind, e.key) for e in by_artist}
    assert ("style", "Romanticism") in {(e.kind, e.key) for e in by_style}


async def test_find_entities_matches_era_phrase(agent_conn: AsyncConnection) -> None:
    nineteenth = await find_entities(agent_conn, "XIX ст.")
    twenties = await find_entities(agent_conn, "1920-ті")

    assert ("era", "xix") in {(e.kind, e.key) for e in nineteenth}
    assert ("era", "xx-early") in {(e.kind, e.key) for e in twenties}


async def test_pick_works_beginner_prefers_famous_but_relaxes_for_single_artist(
    agent_conn: AsyncConnection, catalog: Catalog
) -> None:
    famous, obscure = catalog.artists[0], catalog.artists[1]
    fame = {a.id: 0.5 for a in catalog.artists} | {famous.id: 0.95, obscure.id: 0.05}
    entities = await find_entities(agent_conn, famous.name_uk) + await find_entities(
        agent_conn, obscure.name_uk
    )
    only_obscure = await find_entities(agent_conn, obscure.name_uk)

    picked = await pick_works(agent_conn, entities, "beginner", 1, fame)
    relaxed = await pick_works(agent_conn, only_obscure, "beginner", 1, fame)

    assert [f.artist_id for f in picked][:1] == [famous.id]
    assert [f.artist_id for f in relaxed] == [obscure.id]
    assert all(f.image_n is not None for f in picked + relaxed)


async def test_distractors_advanced_are_closest_by_clip(
    agent_conn: AsyncConnection, catalog: Catalog
) -> None:
    works = catalog.works
    vectors = {
        works[0].id: [1.0, 0.0],
        works[1].id: [0.99, 0.14],
        works[2].id: [0.97, 0.24],
        works[3].id: [0.92, 0.39],
        works[4].id: [-1.0, 0.0],
    }
    ids = np.array(sorted(vectors), dtype=np.int64)
    clip = np.array([vectors[i] for i in ids.tolist()], dtype=np.float32)
    embeddings = Embeddings(ids=ids, clip=clip, pca=clip)
    target = (
        await pick_works(
            agent_conn,
            await find_entities(agent_conn, catalog.artists[0].name_uk),
            "intermediate",
            1,
            {},
        )
    )[0]

    near = await make_distractors(agent_conn, target, "author", "advanced", embeddings)
    far = await make_distractors(agent_conn, target, "author", "beginner", embeddings)

    assert {f.artwork_id for f in near} == {works[1].id, works[2].id, works[3].id}
    assert works[4].id in {f.artwork_id for f in far}


async def test_agent_role_cannot_write(agent_conn: AsyncConnection) -> None:
    with pytest.raises(DBAPIError, match="permission denied"):
        await agent_conn.execute(text("DELETE FROM artworks WHERE id = -1"))
