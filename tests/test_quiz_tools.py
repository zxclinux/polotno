import numpy as np
import pytest
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncSession

from app.features.quizzes.tools import facts_for, find_entities, make_distractors, pick_works
from app.ml.embeddings import Embeddings
from tests.conftest import Catalog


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


async def test_style_distractors_never_share_a_style_with_a_multi_style_target(
    agent_conn: AsyncConnection, catalog: Catalog, session: AsyncSession
) -> None:
    works = catalog.works
    works[0].style = "Romanticism, Realism"
    works[1].style = "Realism"
    await session.commit()
    ids = np.array(sorted(w.id for w in works), dtype=np.int64)
    clip = np.eye(len(ids), 4, dtype=np.float32)
    embeddings = Embeddings(ids=ids, clip=clip, pca=clip)
    target = (await facts_for(agent_conn, [works[0].id]))[works[0].id]

    distractors = await make_distractors(agent_conn, target, "style", "intermediate", embeddings)

    assert works[1].id not in {f.artwork_id for f in distractors}
    assert all(f.style not in target.styles for f in distractors)
