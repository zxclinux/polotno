from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.features.artworks.models import Artwork, Reaction
from app.features.artworks.service import artworks_by_ids
from app.features.auth.models import User
from app.ml.embeddings import Embeddings
from app.ml.similarity import rows_of
from app.ml.taste import Vector, base_vector, mmr, taste_vector

CANDIDATES = 200


@dataclass(frozen=True)
class Pick:
    work: Artwork
    match: int


async def taste_for(
    session: AsyncSession, user: User, embeddings: Embeddings, vectors: Mapping[str, Vector]
) -> Vector | None:
    base = base_vector(user.profile.taste_answers or [], vectors)
    reactions = await session.execute(
        select(Reaction.artwork_id, Reaction.value).where(Reaction.user_id == user.id)
    )
    liked: list[int] = []
    disliked: list[int] = []
    for artwork_id, value in reactions.all():
        (liked if value == "like" else disliked).append(artwork_id)
    return taste_vector(
        base,
        embeddings.clip[rows_of(embeddings, liked)],
        embeddings.clip[rows_of(embeddings, disliked)],
    )


def scores_for(embeddings: Embeddings, taste: Vector) -> dict[int, float]:
    return dict(zip(embeddings.ids.tolist(), (embeddings.clip @ taste).tolist(), strict=True))


async def carousel(
    session: AsyncSession, embeddings: Embeddings, taste: Vector, user_id: int, k: int = 20
) -> list[Pick]:
    scores = embeddings.clip @ taste
    reacted = set(
        await session.scalars(select(Reaction.artwork_id).where(Reaction.user_id == user_id))
    )
    ranked = [int(row) for row in np.argsort(-scores)]
    rows = [row for row in ranked if int(embeddings.ids[row]) not in reacted][:CANDIDATES]
    works = {
        work.id: work
        for work in await artworks_by_ids(session, [int(embeddings.ids[row]) for row in rows])
    }
    rows = [row for row in rows if int(embeddings.ids[row]) in works]
    candidates = [works[int(embeddings.ids[row])] for row in rows]
    picked = mmr(scores[rows], embeddings.clip[rows], [work.artist_id for work in candidates], k)
    ordered = np.sort(scores)
    return [
        Pick(
            work=candidates[i],
            match=round(
                100 * np.searchsorted(ordered, scores[rows[i]], side="right") / len(scores)
            ),
        )
        for i in picked
    ]


def for_you_order(ids: Sequence[int], scores: Mapping[int, float]) -> list[int]:
    return sorted(ids, key=lambda i: (i not in scores, -scores.get(i, 0.0), i))
