from collections.abc import Collection, Mapping
from dataclasses import dataclass

import numpy as np
from sqlalchemy.ext.asyncio import AsyncSession

from app.features.artworks.models import Artwork, ReactionValue
from app.features.artworks.service import artworks_by_ids, reaction_counts
from app.features.auth.models import User
from app.ml.embeddings import Embeddings
from app.ml.popularity import Popularity, blend, zscore
from app.ml.similarity import rows_of
from app.ml.taste import Vector, base_vector, mmr, taste_vector

CANDIDATES = 200
POPULARITY_WEIGHT = 0.5


@dataclass(frozen=True)
class Pick:
    work: Artwork
    match: int


def taste_from(
    user: User,
    reactions: Mapping[int, ReactionValue],
    embeddings: Embeddings,
    vectors: Mapping[str, Vector],
) -> Vector | None:
    base = base_vector(user.profile.taste_answers or [], vectors)
    liked = [i for i, value in reactions.items() if value == "like"]
    disliked = [i for i, value in reactions.items() if value == "dislike"]
    return taste_vector(
        base,
        embeddings.clip[rows_of(embeddings, liked)],
        embeddings.clip[rows_of(embeddings, disliked)],
    )


async def popularity_now(session: AsyncSession, popularity: Popularity) -> Vector:
    likes = np.zeros(len(popularity.ids), dtype=np.int64)
    dislikes = np.zeros(len(popularity.ids), dtype=np.int64)
    for artwork_id, (liked, disliked) in (await reaction_counts(session)).items():
        row = int(np.searchsorted(popularity.ids, artwork_id))
        if row < len(popularity.ids) and popularity.ids[row] == artwork_id:
            likes[row], dislikes[row] = liked, disliked
    return blend(popularity.prior, likes, dislikes)


def hybrid(embeddings: Embeddings, taste: Vector, popularity: Vector) -> Vector:
    return zscore(embeddings.clip @ taste) + POPULARITY_WEIGHT * zscore(popularity)


def scores_for(embeddings: Embeddings, scores: Vector) -> dict[int, float]:
    return dict(zip(embeddings.ids.tolist(), scores.tolist(), strict=True))


async def carousel(
    session: AsyncSession,
    embeddings: Embeddings,
    scores: Vector,
    exclude: Collection[int],
    k: int = 20,
) -> list[Pick]:
    reacted = set(exclude)
    ranked = [int(row) for row in np.argsort(-scores)]
    rows = [row for row in ranked if int(embeddings.ids[row]) not in reacted][:CANDIDATES]
    works = {
        work.id: work
        for work in await artworks_by_ids(session, [int(embeddings.ids[row]) for row in rows])
    }
    rows = [row for row in rows if int(embeddings.ids[row]) in works]
    candidates = [works[int(embeddings.ids[row])] for row in rows]
    picked = mmr(scores[rows], embeddings.clip[rows], [work.artist_id for work in candidates], k)
    median, best = float(np.median(scores)), float(scores.max())
    span = best - median
    return [
        Pick(
            work=candidates[i],
            match=int(np.clip(round(100 * (scores[rows[i]] - median) / span), 0, 100))
            if span > 0
            else 100,
        )
        for i in picked
    ]
