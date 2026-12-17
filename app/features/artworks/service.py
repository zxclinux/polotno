from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import ceil
from typing import Any

from sqlalchemy import ColumnElement, and_, any_, case, func, literal, null, or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import InstrumentedAttribute, contains_eager, selectinload

from app.features.artworks.exceptions import ArtworkNotFoundError
from app.features.artworks.labels import ERAS, TERM_SEPARATOR
from app.features.artworks.models import Artist, Artwork, Interaction, Reaction, ReactionValue
from app.features.artworks.schemas import CatalogQuery, OrderKey

PAGE_SIZE = 24
MAX_ARTWORK_ID = 2**31 - 1
FACETS = ("genre", "style", "era")


async def set_reaction(
    session: AsyncSession, user_id: int, artwork_id: int, value: ReactionValue | None
) -> ReactionValue | None:
    if artwork_id > MAX_ARTWORK_ID or await session.get(Artwork, artwork_id) is None:
        raise ArtworkNotFoundError
    current = await session.get(Reaction, (user_id, artwork_id))
    if (current.value if current else None) == value:
        return value
    if value is None:
        await session.delete(current)
    elif current is None:
        session.add(Reaction(user_id=user_id, artwork_id=artwork_id, value=value))
    else:
        current.value = value
    session.add(Interaction(user_id=user_id, artwork_id=artwork_id, kind=value or "clear"))
    await session.commit()
    return value


async def record_view(session: AsyncSession, user_id: int, artwork_id: int) -> None:
    session.add(Interaction(user_id=user_id, artwork_id=artwork_id, kind="view"))
    await session.commit()


async def reactions_for(
    session: AsyncSession, user_id: int, artwork_ids: Sequence[int]
) -> dict[int, ReactionValue]:
    rows = await session.execute(
        select(Reaction.artwork_id, Reaction.value).where(
            Reaction.user_id == user_id, Reaction.artwork_id.in_(artwork_ids)
        )
    )
    return dict(rows.all())


@dataclass(frozen=True)
class CatalogPage:
    items: list[Artwork]
    total: int
    page: int
    pages: int
    facets: dict[str, list[tuple[str, int]]]


def _terms(column: InstrumentedAttribute[str | None]) -> ColumnElement[list[str]]:
    return func.string_to_array(column, TERM_SEPARATOR)


def _has_term(column: InstrumentedAttribute[str | None], term: str) -> ColumnElement[bool]:
    return literal(term) == any_(_terms(column))


def _era_of_year() -> ColumnElement[str | None]:
    bounded = [(Artwork.year < end, key) for key, (_, end) in ERAS.items() if end is not None]
    last = next(key for key, (_, end) in ERAS.items() if end is None)
    return case((Artwork.year.is_(None), null()), *bounded, else_=literal(last))


def _in_era(era: str) -> ColumnElement[bool]:
    start, end = ERAS[era]
    bounds = [Artwork.year >= start] if start is not None else []
    bounds += [Artwork.year < end] if end is not None else []
    return and_(*bounds)


def _escape_like(text: str) -> str:
    return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _filters(query: CatalogQuery, skip: str | None = None) -> list[ColumnElement[bool]]:
    filters: list[ColumnElement[bool]] = []
    if query.q:
        pattern = f"%{_escape_like(query.q)}%"
        filters.append(
            or_(
                Artwork.title.ilike(pattern, escape="\\"),
                Artist.name.ilike(pattern, escape="\\"),
                Artist.name_uk.ilike(pattern, escape="\\"),
            )
        )
    if query.genre and skip != "genre":
        filters.append(_has_term(Artwork.genre, query.genre))
    if query.style and skip != "style":
        filters.append(_has_term(Artwork.style, query.style))
    if query.era and skip != "era":
        filters.append(_in_era(query.era))
    return filters


def _order(sort: OrderKey, seed: str) -> list[ColumnElement[Any]]:
    by_id = Artwork.id.asc()
    if sort == "new":
        return [Artwork.year.desc().nulls_last(), by_id]
    if sort == "old":
        return [Artwork.year.asc().nulls_last(), by_id]
    if sort == "title":
        return [Artwork.title.asc(), by_id]
    has_image = Artwork.image_n.is_not(None)
    complete = and_(has_image, Artwork.style.is_not(None), Artwork.year.is_not(None))
    group = case((complete, 0), (has_image, 1), else_=2)
    shuffle = func.md5(func.concat(Artwork.id, ":", seed))
    artist_turn = func.row_number().over(partition_by=[group, Artwork.artist_id], order_by=shuffle)
    return [group, artist_turn, shuffle, by_id]


async def _facet(session: AsyncSession, query: CatalogQuery, name: str) -> list[tuple[str, int]]:
    value = (
        _era_of_year()
        if name == "era"
        else func.unnest(_terms(Artwork.genre if name == "genre" else Artwork.style))
    )
    values = (
        select(value.label("value"))
        .join(Artwork.artist)
        .where(*_filters(query, skip=name))
        .subquery()
    )
    count = func.count().label("count")
    rows = await session.execute(
        select(values.c.value, count)
        .where(values.c.value.is_not(None))
        .group_by(values.c.value)
        .order_by(count.desc(), values.c.value)
    )
    counts: list[tuple[str, int]] = [(value, n) for value, n in rows.all()]
    if name == "era":
        counts.sort(key=lambda item: list(ERAS).index(item[0]))
    return counts


async def catalog(
    session: AsyncSession,
    query: CatalogQuery,
    seed: str,
    order: OrderKey | Mapping[int, float],
) -> CatalogPage:
    filters = _filters(query)
    counted = await session.execute(
        select(func.count()).select_from(Artwork).join(Artwork.artist).where(*filters)
    )
    total = counted.scalar_one()
    pages = max(ceil(total / PAGE_SIZE), 1)
    page = min(query.page, pages)
    offset = (page - 1) * PAGE_SIZE
    if isinstance(order, str):
        rows = await session.scalars(
            select(Artwork)
            .join(Artwork.artist)
            .options(contains_eager(Artwork.artist))
            .where(*filters)
            .order_by(*_order(order, seed))
            .offset(offset)
            .limit(PAGE_SIZE)
        )
        items = list(rows)
    else:
        matching = await session.scalars(select(Artwork.id).join(Artwork.artist).where(*filters))
        ranked = sorted(matching, key=lambda i: (i not in order, -order.get(i, 0.0), i))
        items = await artworks_by_ids(session, ranked[offset : offset + PAGE_SIZE])
    facets = {name: await _facet(session, query, name) for name in FACETS}
    return CatalogPage(items, total, page, pages, facets)


async def artwork_detail(session: AsyncSession, artwork_id: int) -> Artwork:
    if artwork_id > MAX_ARTWORK_ID:
        raise ArtworkNotFoundError
    work = await session.scalar(
        select(Artwork).options(selectinload(Artwork.artist)).where(Artwork.id == artwork_id)
    )
    if work is None:
        raise ArtworkNotFoundError
    return work


async def artworks_by_ids(session: AsyncSession, ids: Sequence[int]) -> list[Artwork]:
    rows = await session.scalars(
        select(Artwork).options(selectinload(Artwork.artist)).where(Artwork.id.in_(ids))
    )
    by_id = {work.id: work for work in rows}
    return [by_id[i] for i in ids if i in by_id]


async def same_artist(session: AsyncSession, work: Artwork, k: int) -> list[Artwork]:
    rows = await session.scalars(
        select(Artwork)
        .options(selectinload(Artwork.artist))
        .where(Artwork.artist_id == work.artist_id, Artwork.id != work.id)
        .order_by(*_order("default", seed=str(work.id)))
        .limit(k)
    )
    return list(rows)


async def all_reactions(session: AsyncSession, user_id: int) -> dict[int, ReactionValue]:
    rows = await session.execute(
        select(Reaction.artwork_id, Reaction.value).where(Reaction.user_id == user_id)
    )
    return dict(rows.all())


async def reaction_counts(session: AsyncSession) -> dict[int, tuple[int, int]]:
    rows = await session.execute(
        select(Reaction.artwork_id, Reaction.value, func.count()).group_by(
            Reaction.artwork_id, Reaction.value
        )
    )
    counts: dict[int, tuple[int, int]] = {}
    for artwork_id, value, n in rows.all():
        likes, dislikes = counts.get(artwork_id, (0, 0))
        counts[artwork_id] = (likes + n, dislikes) if value == "like" else (likes, dislikes + n)
    return counts


async def like_counts(session: AsyncSession, artwork_ids: Sequence[int]) -> dict[int, int]:
    rows = await session.execute(
        select(Reaction.artwork_id, func.count())
        .where(Reaction.artwork_id.in_(artwork_ids), Reaction.value == "like")
        .group_by(Reaction.artwork_id)
    )
    return {artwork_id: count for artwork_id, count in rows.all()}


async def liked_page(session: AsyncSession, user_id: int, page: int) -> CatalogPage:
    """The person's liked works, most recently liked first."""
    mine = (Reaction.user_id == user_id) & (Reaction.value == "like")
    total = await session.scalar(select(func.count()).select_from(Reaction).where(mine)) or 0
    pages = max(ceil(total / PAGE_SIZE), 1)
    page = min(max(page, 1), pages)
    rows = await session.scalars(
        select(Artwork)
        .join(Reaction, Reaction.artwork_id == Artwork.id)
        .options(selectinload(Artwork.artist))
        .where(mine)
        .order_by(Reaction.updated_at.desc(), Artwork.id)
        .offset((page - 1) * PAGE_SIZE)
        .limit(PAGE_SIZE)
    )
    return CatalogPage(list(rows), total, page, pages, {})
