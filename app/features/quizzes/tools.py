import random
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from sqlalchemy import ColumnElement, Row, Select, false, or_, select
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine, create_async_engine

from app.core.db import asyncpg_url
from app.features.artworks.labels import (
    ERA_LABELS,
    ERAS,
    GENRE_LABELS,
    STYLE_LABELS,
    era_of,
    style_label,
    terms,
)
from app.features.artworks.models import Artist, Artwork
from app.features.quizzes.questions import Fact, Level, QuestionType, answer
from app.ml.embeddings import Embeddings
from app.ml.popularity import Popularity

EntityKind = Literal["artist", "style", "genre", "era"]
DISTRACTORS = 3
BATCH = 60
PER_ARTIST = 3
ROMAN_ERAS = {
    "xvii": ["xvii-xviii"],
    "xviii": ["xvii-xviii"],
    "xix": ["xix"],
    "xx": ["xx-early", "xx-late"],
    "xxi": ["xxi"],
}
YEAR = re.compile(r"\b(1[5-9]\d\d|20\d\d)")
WORD = re.compile(r"[\w'\u02bc\u2019-]+")


@dataclass(frozen=True)
class ToolContext:
    conn: AsyncConnection
    fame: Mapping[int, float]
    embeddings: Embeddings


@dataclass(frozen=True)
class Entity:
    kind: EntityKind
    key: str
    label: str


def agent_engine(url: str) -> AsyncEngine:
    return create_async_engine(asyncpg_url(url), pool_pre_ping=True)


def _stems(query: str) -> list[str]:
    words = [w.lower() for w in WORD.findall(query) if len(w) >= 4]
    return [w[:-2] if len(w) > 5 else w for w in words]


def _score(stems: list[str], text: str) -> int:
    words = [w.lower() for w in WORD.findall(text)]
    return sum(any(word.startswith(stem) for word in words) for stem in stems)


def _eras(query: str) -> list[str]:
    keys = [key for word in WORD.findall(query.lower()) for key in ROMAN_ERAS.get(word, [])]
    keys += [era for year in YEAR.findall(query) if (era := era_of(int(year)))]
    return keys


async def find_entities(conn: AsyncConnection, query: str) -> list[Entity]:
    stems = _stems(query)
    rows = await conn.execute(select(Artist.id, Artist.name, Artist.name_uk))
    scored = [
        (_score(stems, f"{name} {name_uk or ''}"), Entity("artist", str(i), name_uk or name))
        for i, name, name_uk in rows
    ]
    best = max((score for score, _ in scored), default=0)
    found = [entity for score, entity in scored if best and score == best]
    sources: tuple[tuple[EntityKind, dict[str, str]], ...] = (
        ("style", STYLE_LABELS),
        ("genre", GENRE_LABELS),
    )
    for kind, labels in sources:
        found += [Entity(kind, key, label) for key, label in labels.items() if _score(stems, label)]
    eras = dict.fromkeys(_eras(query))
    found += [Entity("era", key, ERA_LABELS[key]) for key in eras]
    return found


def entity_condition(entity: Entity) -> ColumnElement[bool]:
    if entity.kind == "artist":
        return Artwork.artist_id == int(entity.key)
    if entity.kind == "style":
        return Artwork.style.contains(entity.key)
    if entity.kind == "genre":
        return Artwork.genre.contains(entity.key)
    start, end = ERAS[entity.key]
    return (Artwork.year >= (start or 0)) & (Artwork.year < (end or 10_000))


def _fact(row: Row[int, int | None, str, int, str, str | None, str | None, int | None]) -> Fact:
    artwork_id, image_n, title, artist_id, name, name_uk, style, year = row
    era = era_of(year)
    return Fact(
        artwork_id=artwork_id,
        image_n=image_n,
        title=title,
        artist_id=artist_id,
        artist=name_uk or name,
        style=style_label(terms(style)[0]) if style else None,
        era=ERA_LABELS[era] if era else None,
        styles=tuple(style_label(term) for term in terms(style)) if style else (),
    )


def _facts_query() -> Select[int, int | None, str, int, str, str | None, str | None, int | None]:
    return (
        select(
            Artwork.id,
            Artwork.image_n,
            Artwork.title,
            Artwork.artist_id,
            Artist.name,
            Artist.name_uk,
            Artwork.style,
            Artwork.year,
        )
        .join(Artist, Artist.id == Artwork.artist_id)
        .where(Artwork.image_n.is_not(None))
    )


def _by_level(facts: list[Fact], level: Level, count: int, fame: Mapping[int, float]) -> list[Fact]:
    random.Random(count).shuffle(facts)
    values = np.array(list(fame.values()) or [0.0])
    if level == "beginner":
        cut = float(np.quantile(values, 0.75))
        facts.sort(key=lambda f: (fame.get(f.artist_id, 0.0) < cut, -fame.get(f.artist_id, 0.0)))
    elif level == "advanced":
        cut = float(np.median(values))
        facts.sort(key=lambda f: (fame.get(f.artist_id, 0.0) > cut, fame.get(f.artist_id, 0.0)))
    per_artist: dict[int, int] = {}
    picked = []
    for fact in facts:
        if per_artist.get(fact.artist_id, 0) < PER_ARTIST:
            per_artist[fact.artist_id] = per_artist.get(fact.artist_id, 0) + 1
            picked.append(fact)
    return picked[: 2 * count]


async def pick_works(
    conn: AsyncConnection,
    entities: Sequence[Entity],
    level: Level,
    count: int,
    fame: Mapping[int, float],
) -> list[Fact]:
    """Up to 2 x `count` works with images, requested level first, at most three per artist."""
    condition = or_(*(entity_condition(e) for e in entities)) if entities else false()
    rows = await conn.execute(_facts_query().where(condition).limit(2000))
    return _by_level([_fact(row) for row in rows], level, count, fame)


def _ranked(embeddings: Embeddings, target: Fact, level: Level) -> list[int]:
    ids = embeddings.ids
    row = int(np.searchsorted(ids, target.artwork_id))
    others = [int(i) for i in ids.tolist() if i != target.artwork_id]
    if level == "intermediate" or row >= len(ids) or ids[row] != target.artwork_id:
        random.Random(target.artwork_id).shuffle(others)
        return others
    similarity = embeddings.clip @ embeddings.clip[row]
    order = np.argsort(-similarity if level == "advanced" else similarity, kind="stable")
    return [int(ids[i]) for i in order if ids[i] != target.artwork_id]


async def make_distractors(
    conn: AsyncConnection,
    target: Fact,
    kind: QuestionType,
    level: Level,
    embeddings: Embeddings,
) -> list[Fact]:
    """Three works whose answers differ from the target's and from each other.

    Advanced takes the visually closest works, beginner the farthest, intermediate random ones.
    """
    seen = set(target.styles) if kind == "style" else {answer(kind, target)}
    by_artist = kind in ("author", "work_by_artist")
    chosen: list[Fact] = []
    ranked = _ranked(embeddings, target, level)
    for start in range(0, len(ranked), BATCH):
        batch = ranked[start : start + BATCH]
        rows = await conn.execute(_facts_query().where(Artwork.id.in_(batch)))
        facts = {fact.artwork_id: fact for fact in map(_fact, rows)}
        for artwork_id in batch:
            fact = facts.get(artwork_id)
            value = answer(kind, fact) if fact else None
            if fact is None or value is None or value in seen:
                continue
            if by_artist and fact.artist_id in {target.artist_id, *(f.artist_id for f in chosen)}:
                continue
            seen.add(value)
            chosen.append(fact)
            if len(chosen) == DISTRACTORS:
                return chosen
    return chosen


async def artist_fame(conn: AsyncConnection, popularity: Popularity) -> dict[int, float]:
    rows = await conn.execute(select(Artwork.id, Artwork.artist_id))
    artist_of = dict(rows.tuples().all())
    totals: dict[int, list[float]] = {}
    for artwork_id, prior in zip(popularity.ids.tolist(), popularity.prior.tolist(), strict=True):
        if artwork_id in artist_of:
            totals.setdefault(artist_of[artwork_id], []).append(prior)
    return {artist_id: sum(values) / len(values) for artist_id, values in totals.items()}


async def facts_for(conn: AsyncConnection, artwork_ids: Sequence[int]) -> dict[int, Fact]:
    rows = await conn.execute(_facts_query().where(Artwork.id.in_(artwork_ids)))
    return {fact.artwork_id: fact for fact in map(_fact, rows)}
