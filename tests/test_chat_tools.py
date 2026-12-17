import numpy as np
import pytest
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncSession

from app.features.artworks.models import Artwork
from app.features.chat.tools import (
    ChatContext,
    TasteSummary,
    artwork_details,
    recommend_for_me,
    search_works,
)
from app.features.quizzes.tools import Entity
from app.ml.embeddings import Embeddings
from tests.conftest import Catalog

NO_TASTE = TasteSummary(answers=[], likes=0, dislikes=0, recent_likes=[])


def space(works: list[Artwork], vectors: list[list[float]] | None = None) -> Embeddings:
    ids = sorted(w.id for w in works)
    by_id = {w.id: n for n, w in enumerate(works)}
    clip = (
        np.array([vectors[by_id[i]] for i in ids], dtype=np.float32)
        if vectors is not None
        else np.eye(len(ids), max(len(ids), 2), dtype=np.float32)
    )
    return Embeddings(ids=np.array(ids, dtype=np.int64), clip=clip, pca=clip)


def context(
    conn: AsyncConnection,
    embeddings: Embeddings,
    scores: dict[int, float] | None = None,
    reacted: frozenset[int] = frozenset(),
) -> ChatContext:
    values = np.array(
        [(scores or {}).get(int(i), 0.0) for i in embeddings.ids.tolist()], dtype=np.float32
    )
    return ChatContext(
        conn=conn,
        embeddings=embeddings,
        fame={},
        scores=values,
        reacted=reacted,
        taste=NO_TASTE,
    )


async def test_search_works_by_artist(agent_conn: AsyncConnection, catalog: Catalog) -> None:
    artist, work = catalog.artists[1], catalog.works[1]
    ctx = context(agent_conn, space(catalog.works))

    found = await search_works(ctx, [Entity("artist", str(artist.id), "")])

    assert [w.artwork_id for w in found] == [work.id]
    assert found[0].artist == artist.name_uk and found[0].year == work.year
    assert work.id in ctx.seen


async def test_recommend_for_me_skips_reacted_and_respects_entities(
    agent_conn: AsyncConnection, catalog: Catalog
) -> None:
    works = catalog.works
    scores = {w.id: float(n) for n, w in enumerate(works)}
    best, realist = works[4], works[1]
    ctx = context(agent_conn, space(works), scores, reacted=frozenset({best.id}))

    everything = await recommend_for_me(ctx, [], k=10)
    realism = await recommend_for_me(ctx, [Entity("style", "Realism", "")], k=10)

    assert best.id not in {w.artwork_id for w in everything}
    assert everything[0].artwork_id == works[3].id
    assert [w.artwork_id for w in realism] == [realist.id]


@pytest.mark.parametrize("table", ["chat_messages", "reactions"])
async def test_agent_role_cannot_read_user_tables(agent_conn: AsyncConnection, table: str) -> None:
    with pytest.raises(DBAPIError, match="permission denied"):
        await agent_conn.execute(text(f"SELECT 1 FROM {table} LIMIT 1"))


async def test_artwork_details_without_image_is_not_showable(
    agent_conn: AsyncConnection, catalog: Catalog, session: AsyncSession
) -> None:
    catalog.works[2].image_n = None
    await session.commit()
    ctx = context(agent_conn, space(catalog.works))

    details = await artwork_details(ctx, catalog.works[2].id)

    assert details is not None and details["has_image"] is False
    assert catalog.works[2].id not in ctx.seen
