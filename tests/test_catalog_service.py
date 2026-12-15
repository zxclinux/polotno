import random
from dataclasses import dataclass
from uuid import uuid4

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from app.features.artworks.models import Artist, Artwork
from app.features.artworks.schemas import CatalogQuery
from app.features.artworks.service import CatalogPage, catalog

SEED = "7:2026-12-14"
ORDER = "default"


@dataclass
class Fixture:
    marker: str
    painter: str
    ids: dict[str, int]


@pytest.fixture
async def works(session: AsyncSession) -> Fixture:
    marker = uuid4().hex[:12]
    painter = uuid4().hex[:12]
    first = Artist(name=f"A {marker}", wikiart_slug=marker, nationality="citizen")
    second = Artist(
        name=f"B {painter}",
        name_uk=f"Художниця {painter}",
        wikiart_slug=painter,
        nationality="citizen",
    )
    session.add_all([first, second])
    await session.flush()
    base = random.randint(10**8, 2 * 10**9)
    rows = {
        "complete": (first, "landscape", "Realism", 1850, base),
        "no_style": (first, "landscape", None, 1950, base + 1),
        "combined": (first, "abstract, landscape", "Cubism", 1915, base + 2),
        "portrait": (second, "portrait", "Realism", 1890, None),
        "undated": (second, "portrait", "Realism", None, base + 3),
        "percent": (first, "portrait", None, 2001, None),
    }
    ids = {}
    for key, (artist, genre, style, year, image_n) in rows.items():
        title = f"{marker} 100% твір" if key == "percent" else f"{marker} 1000 {key}"
        work = Artwork(
            artist_id=artist.id,
            title=title,
            genre=genre,
            style=style,
            year=year,
            image_n=image_n,
            source="wikiart",
        )
        session.add(work)
        await session.flush()
        ids[key] = work.id
    return Fixture(marker, painter, ids)


def ids_of(page: CatalogPage) -> list[int]:
    return [work.id for work in page.items]


async def test_search_by_title_and_artist_name_uk(session: AsyncSession, works: Fixture) -> None:
    by_title = await catalog(session, seed=SEED, order=ORDER, query=CatalogQuery(q=works.marker))
    by_painter = await catalog(
        session, seed=SEED, order=ORDER, query=CatalogQuery(q=f"Художниця {works.painter}")
    )

    assert by_title.total == 6
    assert set(ids_of(by_painter)) == {works.ids["portrait"], works.ids["undated"]}


async def test_search_treats_percent_literally(session: AsyncSession, works: Fixture) -> None:
    page = await catalog(
        session, seed=SEED, order=ORDER, query=CatalogQuery(q=f"{works.marker} 100%")
    )

    assert ids_of(page) == [works.ids["percent"]]


async def test_filters_combine(session: AsyncSession, works: Fixture) -> None:
    page = await catalog(
        session,
        seed=SEED,
        order=ORDER,
        query=CatalogQuery(q=works.marker, genre="landscape", era="xix"),
    )

    assert ids_of(page) == [works.ids["complete"]]


async def test_combined_genre_matches_each_term(session: AsyncSession, works: Fixture) -> None:
    page = await catalog(
        session, seed=SEED, order=ORDER, query=CatalogQuery(q=works.marker, genre="abstract")
    )

    assert ids_of(page) == [works.ids["combined"]]


async def test_facets_ignore_own_dimension(session: AsyncSession, works: Fixture) -> None:
    page = await catalog(
        session, seed=SEED, order=ORDER, query=CatalogQuery(q=works.marker, genre="landscape")
    )

    assert dict(page.facets["genre"]) == {"landscape": 3, "abstract": 1, "portrait": 3}
    assert dict(page.facets["style"]) == {"Realism": 1, "Cubism": 1}
    assert dict(page.facets["era"]) == {"xix": 1, "xx-early": 1, "xx-late": 1}


async def test_default_sort_puts_complete_first(session: AsyncSession, works: Fixture) -> None:
    page = await catalog(session, seed=SEED, order=ORDER, query=CatalogQuery(q=works.marker))

    order = ids_of(page)
    assert set(order[:2]) == {works.ids["complete"], works.ids["combined"]}
    assert set(order[2:4]) == {works.ids["no_style"], works.ids["undated"]}
    assert set(order[4:]) == {works.ids["portrait"], works.ids["percent"]}


async def test_new_sort_puts_undated_last(session: AsyncSession, works: Fixture) -> None:
    page = await catalog(session, seed=SEED, order="new", query=CatalogQuery(q=works.marker))

    assert ids_of(page)[0] == works.ids["percent"]
    assert ids_of(page)[-1] == works.ids["undated"]


async def test_page_beyond_last_clamps(session: AsyncSession, works: Fixture) -> None:
    page = await catalog(
        session, seed=SEED, order=ORDER, query=CatalogQuery(q=works.marker, page=99)
    )

    assert (page.page, page.pages, page.total) == (1, 1, 6)


def test_unknown_sort_era_and_page_are_normalized() -> None:
    query = CatalogQuery.model_validate(
        {"sort": "bogus", "era": "bogus", "page": "abc", "q": "  x "}
    )

    assert (query.sort, query.era, query.page, query.q) == (None, None, 1, "x")


@pytest.fixture
async def three_artists(session: AsyncSession) -> tuple[str, dict[int, int]]:
    marker = uuid4().hex[:12]
    owner: dict[int, int] = {}
    base = random.randint(10**8, 2 * 10**9)
    for a in range(3):
        artist = Artist(name=f"R{a} {marker}", wikiart_slug=f"{marker}-{a}", nationality="citizen")
        session.add(artist)
        await session.flush()
        for w in range(3):
            work = Artwork(
                artist_id=artist.id,
                title=f"{marker} {a}{w}",
                genre="portrait",
                style="Realism",
                year=1900,
                image_n=base + a * 3 + w,
                source="wikiart",
            )
            session.add(work)
            await session.flush()
            owner[work.id] = artist.id
    return marker, owner


async def test_default_order_rotates_artists(
    session: AsyncSession, three_artists: tuple[str, dict[int, int]]
) -> None:
    marker, owner = three_artists

    page = await catalog(session, seed=SEED, order=ORDER, query=CatalogQuery(q=marker))

    artists = [owner[i] for i in ids_of(page)]
    assert all(len(set(artists[i : i + 3])) == 3 for i in (0, 3, 6))


async def test_default_order_is_stable_per_seed(
    session: AsyncSession, three_artists: tuple[str, dict[int, int]]
) -> None:
    marker, _ = three_artists
    query = CatalogQuery(q=marker)

    first = ids_of(await catalog(session, seed=SEED, order=ORDER, query=query))
    again = ids_of(await catalog(session, seed=SEED, order=ORDER, query=query))
    other = ids_of(await catalog(session, seed="8:2026-12-15", order=ORDER, query=query))

    assert first == again
    assert first != other


async def test_score_order_puts_unscored_last(session: AsyncSession, works: Fixture) -> None:
    scores = {works.ids["portrait"]: 0.9, works.ids["complete"]: 0.1}

    page = await catalog(session, CatalogQuery(q=works.marker), SEED, scores)

    order = ids_of(page)
    assert order[:2] == [works.ids["portrait"], works.ids["complete"]]
    assert order[2:] == sorted(order[2:])
