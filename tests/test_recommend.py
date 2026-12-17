import random
from uuid import uuid4

import numpy as np
from sqlalchemy.ext.asyncio import AsyncSession

from app.features.artworks.models import Artist, Artwork
from app.features.artworks.service import all_reactions, set_reaction
from app.features.auth.models import Profile, User
from app.features.auth.service import get_user
from app.features.recommend.service import (
    Pick,
    carousel,
    hybrid,
    match_percent,
    ranking_scores,
    taste_from,
    top_rows,
)
from app.ml.embeddings import Embeddings
from app.ml.popularity import zscore
from tests.helpers import new_email


def unit(*values: float) -> np.ndarray:
    vector = np.array(values, dtype=np.float32)
    return vector / np.linalg.norm(vector)


async def make_user(session: AsyncSession) -> User:
    user = User(email=new_email(), name="Анна", password_hash="x" * 60, profile=Profile())
    session.add(user)
    await session.commit()
    stored = await get_user(session, user.id)
    assert stored is not None
    return stored


async def make_works(session: AsyncSession, count: int) -> tuple[list[int], list[int]]:
    artists = []
    for _ in range(2):
        marker = uuid4().hex[:12]
        artist = Artist(name=f"A {marker}", wikiart_slug=marker, nationality="citizen")
        session.add(artist)
        artists.append(artist)
    await session.flush()
    ids, owners = [], []
    for i in range(count):
        owner = artists[0] if i < count - 2 else artists[1]
        work = Artwork(
            id=random.randint(10**9, 2 * 10**9),
            artist_id=owner.id,
            title=f"Твір {i}",
            source="wikiart",
        )
        session.add(work)
        ids.append(work.id)
        owners.append(owner.id)
    await session.commit()
    return ids, owners


async def taste_for(session: AsyncSession, user: User, embeddings: Embeddings) -> np.ndarray | None:
    return taste_from(user, await all_reactions(session, user.id), embeddings, {})


async def picks_for(
    session: AsyncSession, embeddings: Embeddings, taste: np.ndarray, user: User, k: int
) -> list[Pick]:
    scores = hybrid(embeddings, taste, np.zeros(len(embeddings.ids), dtype=np.float32))
    reacted = (await all_reactions(session, user.id)).keys()
    return await carousel(session, embeddings, scores, reacted, k)


def space(ids: list[int], vectors: list[np.ndarray]) -> Embeddings:
    order = np.argsort(ids)
    clip = np.stack(vectors)[order].astype(np.float32)
    return Embeddings(ids=np.array(ids, dtype=np.int64)[order], clip=clip, pca=clip)


async def test_unlike_restores_previous_taste(session: AsyncSession) -> None:
    user = await make_user(session)
    (a, b), _ = await make_works(session, 2)
    embeddings = space([a, b], [unit(1, 0), unit(0, 1)])

    await set_reaction(session, user.id, a, "like")
    first = await taste_for(session, user, embeddings)
    await set_reaction(session, user.id, b, "like")
    both = await taste_for(session, user, embeddings)
    await set_reaction(session, user.id, b, None)
    again = await taste_for(session, user, embeddings)

    np.testing.assert_allclose(first, unit(1, 0))
    np.testing.assert_allclose(both, unit(1, 1), atol=1e-6)
    np.testing.assert_allclose(again, first)


async def test_likes_without_embeddings_are_ignored(session: AsyncSession) -> None:
    user = await make_user(session)
    (a, b), _ = await make_works(session, 2)
    embeddings = space([b], [unit(1, 0)])

    await set_reaction(session, user.id, a, "like")

    assert await taste_for(session, user, embeddings) is None


async def test_carousel_excludes_reacted_and_caps_artist(session: AsyncSession) -> None:
    user = await make_user(session)
    ids, owners = await make_works(session, 8)
    rng = np.random.default_rng(0)
    vectors = [unit(1, 0.05 * i, *rng.random(2)) for i in range(8)]
    embeddings = space(ids, vectors)
    await set_reaction(session, user.id, ids[0], "like")

    picks = await picks_for(session, embeddings, unit(1, 0, 0, 0), user, k=5)

    picked = [pick.work.id for pick in picks]
    assert ids[0] not in picked
    assert len(picked) == 5
    assert sum(1 for i in picked if owners[ids.index(i)] == owners[0]) <= 3


async def test_match_spreads_between_median_and_best(session: AsyncSession) -> None:
    user = await make_user(session)
    ids, _ = await make_works(session, 5)
    vectors = [unit(1, 0), unit(0.9, 0.2), unit(0.7, 0.7), unit(0.2, 0.9), unit(0, 1)]
    embeddings = space(ids, vectors)

    picks = await picks_for(session, embeddings, unit(1, 0), user, k=5)

    matches = {pick.work.id: pick.match for pick in picks}
    assert matches[ids[0]] == 100
    assert 0 < matches[ids[1]] < 100
    assert matches[ids[3]] == matches[ids[4]] == 0


def test_hybrid_prefers_popular_among_equals() -> None:
    embeddings = space([10, 20, 30], [unit(1, 1), unit(1, -1), unit(-1, 0)])

    scores = hybrid(embeddings, unit(1, 0), np.array([0.0, 1.0, 0.5], dtype=np.float32))

    assert scores[1] > scores[0] > scores[2]


def test_top_rows_respects_allowed_and_exclude() -> None:
    embeddings = space([10, 20, 30, 40], [unit(1, 0)] * 4)
    scores = np.array([0.1, 0.9, 0.5, 0.7], dtype=np.float32)

    rows = top_rows(embeddings, scores, exclude={20}, allowed={10, 20, 30})

    assert [int(embeddings.ids[row]) for row in rows] == [30, 10]


def test_match_percent_bounds() -> None:
    scores = np.array([0.0, 1.0, 2.0], dtype=np.float32)

    assert match_percent(scores, 2.0) == 100
    assert match_percent(scores, 1.0) == 0
    assert match_percent(np.ones(3, dtype=np.float32), 1.0) == 100


def test_ranking_scores_without_taste_is_popularity_zscore() -> None:
    embeddings = space([10, 20, 30], [unit(1, 0)] * 3)
    popularity = np.array([0.1, 0.5, 0.9], dtype=np.float32)

    scores = ranking_scores(embeddings, None, popularity)

    np.testing.assert_allclose(scores, zscore(popularity))
