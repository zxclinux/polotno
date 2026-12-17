from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import Row, Select, or_, select
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncSession

from app.features.artworks.labels import genre_label, style_label, terms
from app.features.artworks.models import Artist, Artwork, Reaction, ReactionValue
from app.features.auth.models import User
from app.features.onboarding.options import STEPS
from app.features.quizzes.tools import Entity, entity_condition
from app.features.recommend.service import match_percent, top_rows
from app.ml.embeddings import Embeddings
from app.ml.similarity import similar
from app.ml.taste import Vector, mmr

MAX_WORKS = 30
PER_ARTIST = 3
BIO_LENGTH = 1500
RECENT_LIKES = 5
OPTION_LABELS = {option.key: option.label for step in STEPS for option in step.options}


@dataclass(frozen=True)
class TasteSummary:
    answers: list[str]
    likes: int
    dislikes: int
    recent_likes: list[str]


@dataclass
class ChatContext:
    """What one curator turn may see; `seen` and `called` record what its tools returned."""

    conn: AsyncConnection
    embeddings: Embeddings
    fame: Mapping[int, float]
    scores: Vector
    reacted: frozenset[int]
    taste: TasteSummary
    seen: set[int] = field(default_factory=set)
    called: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class WorkInfo:
    artwork_id: int
    title: str
    artist: str
    year: int | None
    style: str | None
    genre: str | None


@dataclass(frozen=True)
class RecommendedWork(WorkInfo):
    match: int


WorkRow = Row[int, str, int, str, str | None, int | None, str | None, str | None]


def _works_query() -> Select[int, str, int, str, str | None, int | None, str | None, str | None]:
    return (
        select(
            Artwork.id,
            Artwork.title,
            Artwork.artist_id,
            Artist.name,
            Artist.name_uk,
            Artwork.year,
            Artwork.style,
            Artwork.genre,
        )
        .join(Artist, Artist.id == Artwork.artist_id)
        .where(Artwork.image_n.is_not(None))
    )


def _info(row: WorkRow) -> WorkInfo:
    artwork_id, title, _, name, name_uk, year, style, genre = row
    return WorkInfo(
        artwork_id=artwork_id,
        title=title,
        artist=name_uk or name,
        year=year,
        style=style_label(terms(style)[0]) if style else None,
        genre=genre_label(terms(genre)[0]) if genre else None,
    )


def _capped(rows: Iterable[WorkRow], k: int) -> list[WorkRow]:
    per_artist: dict[int, int] = {}
    kept = []
    for row in rows:
        if per_artist.get(row[2], 0) < PER_ARTIST:
            per_artist[row[2]] = per_artist.get(row[2], 0) + 1
            kept.append(row)
            if len(kept) == k:
                break
    return kept


def _remember[T: WorkInfo](ctx: ChatContext, works: list[T]) -> list[T]:
    ctx.seen.update(work.artwork_id for work in works)
    return works


async def _rows_by_id(ctx: ChatContext, ids: Sequence[int]) -> dict[int, WorkRow]:
    rows = await ctx.conn.execute(_works_query().where(Artwork.id.in_(ids)))
    return {row[0]: row for row in rows}


async def search_works(ctx: ChatContext, entities: Sequence[Entity], k: int = 10) -> list[WorkInfo]:
    """Works with images for the entities: better-known artists first, at most three per artist."""
    if not entities:
        return []
    query = _works_query().where(or_(*(entity_condition(e) for e in entities)))
    rows = list(await ctx.conn.execute(query.order_by(Artwork.id).limit(2000)))
    rows.sort(key=lambda row: -ctx.fame.get(row[2], 0.0))
    return _remember(ctx, [_info(row) for row in _capped(rows, min(k, MAX_WORKS))])


async def artwork_details(ctx: ChatContext, artwork_id: int) -> dict[str, Any] | None:
    row = (
        await ctx.conn.execute(
            select(
                Artwork.id,
                Artwork.title,
                Artist.name,
                Artist.name_uk,
                Artwork.year,
                Artwork.style,
                Artwork.genre,
                Artwork.image_n,
                Artist.birth_year,
                Artist.death_year,
                Artist.birth_place,
                Artist.movements,
                Artist.bio,
            )
            .join(Artist, Artist.id == Artwork.artist_id)
            .where(Artwork.id == artwork_id)
        )
    ).first()
    if row is None:
        return None
    if row.image_n is not None:
        ctx.seen.add(row.id)
    years = "-".join(str(y) for y in (row.birth_year, row.death_year) if y is not None)
    return {
        "artwork_id": row.id,
        "title": row.title,
        "artist": row.name_uk or row.name,
        "year": row.year,
        "style": style_label(row.style) if row.style else None,
        "genre": genre_label(row.genre) if row.genre else None,
        "has_image": row.image_n is not None,
        "artist_years": years or None,
        "birth_place": row.birth_place,
        "movements": row.movements,
        "artist_bio": row.bio[:BIO_LENGTH] if row.bio else None,
    }


async def similar_works(ctx: ChatContext, artwork_id: int, k: int = 6) -> list[WorkInfo]:
    k = min(k, MAX_WORKS)
    ids = similar(ctx.embeddings, artwork_id, 2 * k)
    rows = await _rows_by_id(ctx, ids)
    return _remember(ctx, [_info(rows[i]) for i in ids if i in rows][:k])


async def recommend_for_me(
    ctx: ChatContext, entities: Sequence[Entity], k: int = 30
) -> list[RecommendedWork]:
    """The catalog carousel's candidates for this user, optionally limited to the entities."""
    allowed = None
    if entities:
        matching = await ctx.conn.execute(
            select(Artwork.id).where(
                Artwork.image_n.is_not(None), or_(*(entity_condition(e) for e in entities))
            )
        )
        allowed = set(matching.scalars())
    embeddings, scores = ctx.embeddings, ctx.scores
    rows = top_rows(embeddings, scores, ctx.reacted, allowed)
    found = await _rows_by_id(ctx, [int(embeddings.ids[row]) for row in rows])
    rows = [row for row in rows if int(embeddings.ids[row]) in found]
    facts = [found[int(embeddings.ids[row])] for row in rows]
    picked = mmr(
        scores[rows], embeddings.clip[rows], [fact[2] for fact in facts], min(k, MAX_WORKS)
    )
    works = [
        RecommendedWork(
            **vars(_info(facts[i])), match=match_percent(scores, float(scores[rows[i]]))
        )
        for i in picked
    ]
    return _remember(ctx, works)


def my_taste(ctx: ChatContext) -> TasteSummary:
    return ctx.taste


async def taste_summary(
    session: AsyncSession, user: User, reactions: Mapping[int, ReactionValue]
) -> TasteSummary:
    rows = await session.execute(
        select(Artwork.title, Artist.name, Artist.name_uk)
        .select_from(Reaction)
        .join(Artwork, Artwork.id == Reaction.artwork_id)
        .join(Artist, Artist.id == Artwork.artist_id)
        .where(Reaction.user_id == user.id, Reaction.value == "like")
        .order_by(Reaction.updated_at.desc())
        .limit(RECENT_LIKES)
    )
    values = list(reactions.values())
    return TasteSummary(
        answers=[OPTION_LABELS[k] for k in user.profile.taste_answers or [] if k in OPTION_LABELS],
        likes=values.count("like"),
        dislikes=values.count("dislike"),
        recent_likes=[f"{title} — {name_uk or name}" for title, name, name_uk in rows],
    )
