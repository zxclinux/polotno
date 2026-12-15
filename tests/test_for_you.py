import random
import re
from collections.abc import AsyncIterator
from dataclasses import dataclass
from uuid import uuid4

import numpy as np
import pytest
from fastapi import FastAPI
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from app.features.artworks.models import Artist, Artwork
from app.ml.embeddings import Embeddings
from app.ml.popularity import Popularity
from tests.helpers import join, sign_up

PORTRAIT = np.array([1, 0, 0, 0], dtype=np.float32)
LANDSCAPE = np.array([0, 1, 0, 0], dtype=np.float32)


@dataclass
class World:
    marker: str
    portraits: list[int]
    landscapes: list[int]


@pytest.fixture
async def world(session: AsyncSession, started_app: FastAPI) -> AsyncIterator[World]:
    marker = uuid4().hex[:12]
    ids: dict[str, list[int]] = {"portrait": [], "landscape": []}
    vectors = []
    for kind, axis in (("portrait", PORTRAIT), ("landscape", LANDSCAPE)):
        artist = Artist(name=f"{kind} {marker}", wikiart_slug=f"{marker}-{kind}", nationality="x")
        session.add(artist)
        await session.flush()
        for i in range(13):
            work = Artwork(
                id=random.randint(10**9, 2 * 10**9),
                artist_id=artist.id,
                title=f"{marker} {kind} {i}",
                genre=kind,
                source="wikiart",
            )
            session.add(work)
            ids[kind].append(work.id)
            noise = np.array([0, 0, 0.3 * i / 13, 0.1], dtype=np.float32)
            vectors.append((work.id, (axis + noise) / np.linalg.norm(axis + noise)))
    await session.commit()
    vectors.sort()
    clip = np.stack([v for _, v in vectors]).astype(np.float32)
    embeddings = Embeddings(
        ids=np.array([i for i, _ in vectors], dtype=np.int64), clip=clip, pca=clip
    )
    state = started_app.state
    shipped = state.embeddings, state.taste_vectors, state.popularity
    state.embeddings = embeddings
    flat = np.zeros(len(embeddings.ids), dtype=np.float32)
    state.popularity = Popularity(ids=embeddings.ids, prior=flat)
    state.taste_vectors = {"genres:portrait": PORTRAIT, "genres:landscape": LANDSCAPE}
    yield World(marker, ids["portrait"], ids["landscape"])
    state.embeddings, state.taste_vectors, state.popularity = shipped


async def answering(client: AsyncClient, *answers: str) -> AsyncClient:
    await sign_up(client)
    await client.post("/onboarding", data={"answers": list(answers)})
    return client


def card_ids(html: str) -> list[int]:
    grid = html[html.index('class="grid"') :]
    return [int(i) for i in re.findall(r'class="card-link" href="/artworks/(\d+)"', grid)]


def sort_summary(html: str) -> str:
    tail = html[html.index('id="filter-sort"') :]
    return tail[: tail.index("</summary>")]


async def test_default_sort_is_for_you_with_taste(client: AsyncClient, world: World) -> None:
    await answering(client, "genres:portrait")

    page = await client.get("/catalog", params={"q": world.marker})

    assert "Для тебе" in sort_summary(page.text)
    assert card_ids(page.text)[0] in world.portraits


async def test_default_sort_is_default_without_taste(client: AsyncClient, world: World) -> None:
    await join(client)

    page = await client.get("/catalog", params={"q": world.marker})

    assert "Добірка" in sort_summary(page.text)


async def test_for_you_without_taste_falls_back(client: AsyncClient, world: World) -> None:
    await join(client)

    page = await client.get("/catalog", params={"q": world.marker, "sort": "for_you"})

    assert page.status_code == 200
    assert "Добірка" in sort_summary(page.text)
    assert 'aria-disabled="true"' in page.text


async def test_two_accounts_get_different_for_you_order(
    client: AsyncClient, started_app: FastAPI, world: World
) -> None:
    await answering(client, "genres:portrait")
    portrait_first = card_ids((await client.get("/catalog", params={"q": world.marker})).text)[0]
    client.cookies.clear()
    await answering(client, "genres:landscape")
    landscape_first = card_ids((await client.get("/catalog", params={"q": world.marker})).text)[0]

    assert portrait_first in world.portraits
    assert landscape_first in world.landscapes


async def test_likes_shift_for_you_order(client: AsyncClient, world: World) -> None:
    await join(client)
    await client.put(f"/api/artworks/{world.landscapes[5]}/reaction", json={"value": "like"})

    page = await client.get("/catalog", params={"q": world.marker})

    assert "Для тебе" in sort_summary(page.text)
    assert card_ids(page.text)[0] in world.landscapes


async def test_for_you_respects_filters_and_page_two(client: AsyncClient, world: World) -> None:
    await answering(client, "genres:portrait")

    filtered = await client.get("/catalog", params={"q": world.marker, "genre": "landscape"})
    second = await client.get("/catalog", params={"q": world.marker, "page": "2"})

    assert set(card_ids(filtered.text)) <= set(world.landscapes)
    assert len(card_ids(second.text)) == 2
    assert set(card_ids(second.text)) <= set(world.landscapes)


async def test_for_you_empty_filter_and_page_99(client: AsyncClient, world: World) -> None:
    await answering(client, "genres:portrait")

    page = await client.get("/catalog", params={"q": world.marker, "genre": "icon", "page": "99"})

    assert page.status_code == 200
    assert "Нічого не знайшли" in page.text


async def test_carousel_only_on_first_unfiltered_page(client: AsyncClient, world: World) -> None:
    await answering(client, "genres:portrait")

    plain = await client.get("/catalog")
    filtered = await client.get("/catalog", params={"genre": "portrait"})
    second = await client.get("/catalog", params={"page": "2"})

    assert "Дібрано для тебе" in plain.text
    assert "збіг" in plain.text
    assert "Дібрано для тебе" not in filtered.text
    assert "Дібрано для тебе" not in second.text


async def test_carousel_hidden_without_taste(client: AsyncClient, world: World) -> None:
    await join(client)

    page = await client.get("/catalog")

    assert "Дібрано для тебе" not in page.text


async def test_choosing_dobirka_writes_sort_default_when_taste_exists(
    client: AsyncClient, world: World
) -> None:
    await answering(client, "genres:portrait")

    page = await client.get("/catalog", params={"q": world.marker})

    menu = page.text[page.text.index('aria-labelledby="filter-sort"') :]
    menu = menu[: menu.index("</div>")]
    assert re.search(r'href="[^"]*sort=default[^"]*"[^>]*><span>Добірка', menu)
    assert re.search(r'href="(/catalog\?q=[^"&]*)"[^>]*aria-current="true"><span>Для тебе', menu)


async def test_catalog_reads_reactions_once(
    client: AsyncClient, started_app: FastAPI, world: World
) -> None:
    from sqlalchemy import event

    from app.core.db import engine

    await answering(client, "genres:portrait")
    statements: list[str] = []

    def record(conn: object, cursor: object, statement: str, *rest: object) -> None:
        statements.append(statement)

    event.listen(engine.sync_engine, "before_cursor_execute", record)
    try:
        await client.get("/catalog")
    finally:
        event.remove(engine.sync_engine, "before_cursor_execute", record)

    user_reactions = [s for s in statements if "FROM reactions" in s and "user_id" in s]
    assert len(user_reactions) == 1


async def test_carousel_is_a_region_with_js_only_arrows(client: AsyncClient, world: World) -> None:
    await answering(client, "genres:portrait")

    page = (await client.get("/catalog")).text

    assert re.search(r'class="carousel"[^>]*role="region"', page)
    assert all(" hidden" in tag for tag in re.findall(r"<button[^>]*data-rail[^>]*>", page))
