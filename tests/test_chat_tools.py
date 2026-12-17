import random
from collections.abc import AsyncIterator

import numpy as np
import pytest
from sqlalchemy import delete, text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncSession

from app.features.artworks.models import Artwork
from app.features.artworks.service import set_reaction
from app.features.auth.models import Profile, User
from app.features.chat.tools import (
    ChatContext,
    TasteSummary,
    artwork_details,
    recommend_for_me,
    search_works,
    similar_works,
    taste_summary,
)
from app.features.quizzes.tools import Entity
from app.ml.embeddings import Embeddings
from tests.conftest import Catalog
from tests.helpers import new_email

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


@pytest.fixture
async def prolific(session: AsyncSession, catalog: Catalog) -> AsyncIterator[list[Artwork]]:
    """Five more works by the catalog's first artist."""
    artist = catalog.artists[0]
    works = [
        Artwork(
            id=random.randint(10**9, 2 * 10**9),
            artist_id=artist.id,
            title=f"Ще твір {n}",
            style="Romanticism",
            image_n=random.randint(10**9, 2 * 10**9),
            source="wikiart",
        )
        for n in range(5)
    ]
    session.add_all(works)
    await session.commit()
    yield works
    await session.execute(delete(Artwork).where(Artwork.id.in_([w.id for w in works])))
    await session.commit()


async def test_search_works_by_artist(agent_conn: AsyncConnection, catalog: Catalog) -> None:
    artist, work = catalog.artists[1], catalog.works[1]
    ctx = context(agent_conn, space(catalog.works))

    found = await search_works(ctx, [Entity("artist", str(artist.id), "")])

    assert [w.artwork_id for w in found] == [work.id]
    assert found[0].artist == artist.name_uk and found[0].year == work.year
    assert work.id in ctx.seen


async def test_search_works_caps_three_per_artist(
    agent_conn: AsyncConnection, catalog: Catalog, prolific: list[Artwork]
) -> None:
    ctx = context(agent_conn, space(catalog.works))

    found = await search_works(ctx, [Entity("artist", str(catalog.artists[0].id), "")])

    assert len(found) == 3


async def test_artwork_details_has_bio_and_unknown_is_none(
    agent_conn: AsyncConnection, catalog: Catalog, session: AsyncSession
) -> None:
    catalog.artists[2].bio = "Народився над морем."
    await session.commit()
    ctx = context(agent_conn, space(catalog.works))

    details = await artwork_details(ctx, catalog.works[2].id)
    missing = await artwork_details(ctx, 1)

    assert details is not None and details["artist_bio"] == "Народився над морем."
    assert details["title"] == catalog.works[2].title
    assert catalog.works[2].id in ctx.seen
    assert missing is None


async def test_similar_works_excludes_itself(agent_conn: AsyncConnection, catalog: Catalog) -> None:
    works = catalog.works
    vectors = [[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [-1.0, 0.0], [0.5, 0.5]]
    ctx = context(agent_conn, space(works, vectors))

    found = await similar_works(ctx, works[0].id, k=2)

    assert [w.artwork_id for w in found] == [works[1].id, works[4].id]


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


async def test_recommend_for_me_match_in_range(
    agent_conn: AsyncConnection, catalog: Catalog
) -> None:
    works = catalog.works
    ctx = context(agent_conn, space(works), {w.id: float(n) for n, w in enumerate(works)})

    found = await recommend_for_me(ctx, [], k=10)

    assert all(0 <= w.match <= 100 for w in found)
    assert found[0].match == max(w.match for w in found) == 100


async def test_taste_summary_labels_and_recent_likes(
    session: AsyncSession, catalog: Catalog
) -> None:
    user = User(
        email=new_email(),
        name="Анна",
        password_hash="x" * 60,
        profile=Profile(taste_answers=["directions:realism"]),
    )
    session.add(user)
    await session.commit()
    first, second = catalog.works[0], catalog.works[1]
    await set_reaction(session, user.id, first.id, "like")
    await set_reaction(session, user.id, second.id, "dislike")

    summary = await taste_summary(session, user, {first.id: "like", second.id: "dislike"})

    assert summary.answers == ["Реалізм"]
    assert (summary.likes, summary.dislikes) == (1, 1)
    assert summary.recent_likes == [f"{first.title} — {catalog.artists[0].name_uk}"]
    await session.execute(delete(User).where(User.id == user.id))
    await session.commit()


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
