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
from app.ml.two_tower import TwoTower, person_vector, scores

CANDIDATES = 200
POPULARITY_WEIGHT = 0.5
# From this many reactions the Two-Tower ranks (docs/DATA.md, «Рекомендації (Г3)»).
TWO_TOWER_FROM = 10
REACTION_WEIGHT = {"like": 1.0, "dislike": -1.0}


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


def two_tower_scores(model: TwoTower, reactions: Mapping[int, ReactionValue]) -> Vector | None:
    """Two-Tower scores for the whole catalog once the person has TWO_TOWER_FROM reactions."""
    if len(reactions) < TWO_TOWER_FROM:
        return None
    ids = list(reactions)
    rows = np.searchsorted(model.ids, ids)
    known = (rows < len(model.ids)) & (model.ids[np.minimum(rows, len(model.ids) - 1)] == ids)
    if not known.any():
        return None
    weights = np.array([REACTION_WEIGHT[reactions[i]] for i in ids], dtype=np.float32)
    return scores(model, person_vector(model, rows[known], weights[known]))


def personal_scores(
    embeddings: Embeddings, taste: Vector | None, popularity: Vector, tower: Vector | None
) -> Vector | None:
    """Two-Tower + popularity with enough reactions, else the taste hybrid; None without either."""
    if tower is not None:
        return zscore(tower) + POPULARITY_WEIGHT * zscore(popularity)
    return hybrid(embeddings, taste, popularity) if taste is not None else None


def ranking_scores(
    embeddings: Embeddings, taste: Vector | None, popularity: Vector, tower: Vector | None = None
) -> Vector:
    personal = personal_scores(embeddings, taste, popularity, tower)
    return personal if personal is not None else zscore(popularity)


def scores_for(embeddings: Embeddings, scores: Vector) -> dict[int, float]:
    return dict(zip(embeddings.ids.tolist(), scores.tolist(), strict=True))


def top_rows(
    embeddings: Embeddings,
    scores: Vector,
    exclude: Collection[int],
    allowed: Collection[int] | None = None,
    n: int = CANDIDATES,
) -> list[int]:
    skipped, kept = set(exclude), set(allowed) if allowed is not None else None
    rows = []
    for row in np.argsort(-scores):
        artwork_id = int(embeddings.ids[row])
        if artwork_id in skipped or (kept is not None and artwork_id not in kept):
            continue
        rows.append(int(row))
        if len(rows) == n:
            break
    return rows


def match_percent(scores: Vector, value: float) -> int:
    median, best = float(np.median(scores)), float(scores.max())
    span = best - median
    return int(np.clip(round(100 * (value - median) / span), 0, 100)) if span > 0 else 100


async def carousel(
    session: AsyncSession,
    embeddings: Embeddings,
    scores: Vector,
    exclude: Collection[int],
    k: int = 20,
) -> list[Pick]:
    rows = top_rows(embeddings, scores, exclude)
    works = {
        work.id: work
        for work in await artworks_by_ids(session, [int(embeddings.ids[row]) for row in rows])
    }
    rows = [row for row in rows if int(embeddings.ids[row]) in works]
    candidates = [works[int(embeddings.ids[row])] for row in rows]
    picked = mmr(scores[rows], embeddings.clip[rows], [work.artist_id for work in candidates], k)
    return [
        Pick(work=candidates[i], match=match_percent(scores, float(scores[rows[i]])))
        for i in picked
    ]
