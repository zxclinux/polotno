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


async def test_page_beyond_last_clamps(session: AsyncSession, works: Fixture) -> None:
    page = await catalog(
        session, seed=SEED, order=ORDER, query=CatalogQuery(q=works.marker, page=99)
    )

    assert (page.page, page.pages, page.total) == (1, 1, 6)
