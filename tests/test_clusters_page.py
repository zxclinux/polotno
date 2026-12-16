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
from app.ml.clusters import ClusterInfo, Clusters
from app.ml.embeddings import Embeddings
from tests.helpers import join, sign_up

BIG = 30
SMALL = 7


@dataclass
class Space:
    big: list[int]
    missing: int
    vectors: dict[int, np.ndarray]


def partition(ids: np.ndarray, big: set[int], k: int) -> np.ndarray:
    others = [i for i in ids.tolist() if i not in big]
    labels = {i: 0 for i in big} | {i: 1 + n % (k - 1) for n, i in enumerate(others)}
    return np.array([labels[i] for i in ids.tolist()], dtype=np.int16)


@pytest.fixture
async def space(session: AsyncSession, started_app: FastAPI) -> AsyncIterator[Space]:
    marker = uuid4().hex[:12]
    artist = Artist(name=f"C {marker}", wikiart_slug=f"{marker}-c", nationality="x")
    session.add(artist)
    await session.flush()
    created = []
    for n in range(BIG + SMALL):
        work = Artwork(
            id=random.randint(10**9, 2 * 10**9),
            artist_id=artist.id,
            title=f"{marker} {n}",
            source="wikiart",
            image_n=random.randint(10**9, 2 * 10**9),
        )
        session.add(work)
        created.append(work.id)
    await session.commit()
    missing = 2 * 10**9 + 1
    big = [*created[:BIG], missing]
    ids = np.array(sorted([*created, missing]), dtype=np.int64)
    vectors = {i: np.array([float(n * n), 0.0], dtype=np.float32) for n, i in enumerate(big)}
    vectors |= {i: np.array([0.0, 50.0], dtype=np.float32) for i in created[BIG:]}
    pca = np.stack([vectors[i] for i in ids.tolist()])
    labels = {
        "kmeans-8": partition(ids, set(big), 8),
        "kmeans-16": partition(ids, set(big), 16),
        "hdbscan": np.where(np.isin(ids, big), 0, -1).astype(np.int16),
    }
    legend = {
        key: [
            ClusterInfo(f"Група {c} {key}", int((value == c).sum()))
            for c in range(int(value.max()) + 1)
        ]
        for key, value in labels.items()
    }
    state = started_app.state
    shipped = state.clusters, state.embeddings, getattr(state, "cluster_map", None)
    state.clusters = Clusters(
        ids=ids,
        xy=np.zeros((len(ids), 2), dtype=np.float32),
        labels=labels,
        legend=legend,
        noise={key: int((value < 0).sum()) for key, value in labels.items()},
    )
    state.embeddings = Embeddings(ids=ids, clip=pca, pca=pca)
    state.cluster_map = None
    yield Space(big[:BIG], missing, vectors)
    state.clusters, state.embeddings, state.cluster_map = shipped


def legend_rows(html: str) -> list[str]:
    return re.findall(r'class="leg-name">([^<]+)<', html)


def hall_ids(html: str) -> list[int]:
    return [int(i) for i in re.findall(r'class="card-link" href="/artworks/(\d+)"', html)]


async def test_page_shows_legend_for_default_config(client: AsyncClient, space: Space) -> None:
    await join(client)

    page = (await client.get("/clusters")).text

    assert len(legend_rows(page)) == 8
    assert "Група 0 kmeans-8" in page
    assert 'class="hall"' not in page


async def test_bad_params_fall_back(client: AsyncClient, space: Space) -> None:
    await join(client)

    fallback = await client.get("/clusters", params={"algo": "xyz", "k": "abc"})
    clamped = await client.get("/clusters", params={"k": "99"})

    assert fallback.status_code == clamped.status_code == 200
    assert len(legend_rows(fallback.text)) == 8
    assert re.search(r"<output[^>]*>16</output>", clamped.text)


async def test_unknown_or_noise_cluster_selects_nothing(client: AsyncClient, space: Space) -> None:
    await join(client)

    for cluster in ("-1", "50", "x"):
        page = await client.get("/clusters", params={"cluster": cluster})
        assert page.status_code == 200
        assert 'class="hall"' not in page.text


async def test_hall_lists_only_its_cluster_most_typical_first(
    client: AsyncClient, space: Space
) -> None:
    await join(client)

    first = await client.get("/clusters/works", params={"cluster": "0"})
    second = await client.get("/clusters/works", params={"cluster": "0", "page": "2"})

    shown = hall_ids(first.text) + hall_ids(second.text)
    centre = np.mean([space.vectors[i] for i in [*space.big, space.missing]], axis=0)
    expected = sorted(
        space.big, key=lambda i: (float(np.linalg.norm(space.vectors[i] - centre)), i)
    )
    assert len(hall_ids(first.text)) == 24
    assert shown == expected
    assert "data-more" in first.text
    assert "data-more" not in second.text


async def test_hall_page_past_end_is_empty(client: AsyncClient, space: Space) -> None:
    await join(client)

    response = await client.get("/clusters/works", params={"cluster": "0", "page": "9"})

    assert response.status_code == 200
    assert hall_ids(response.text) == []
    assert "data-more" not in response.text


async def test_missing_artwork_is_skipped(client: AsyncClient, space: Space) -> None:
    await join(client)

    page = await client.get("/clusters", params={"cluster": "0"})
    points = (await client.get("/api/clusters/map")).json()

    assert page.status_code == 200
    assert 'class="hall"' in page.text
    assert space.missing not in points["ids"]
    assert set(space.big) <= set(points["ids"])


async def test_algo_and_k_links_drop_cluster(client: AsyncClient, space: Space) -> None:
    await join(client)

    page = (await client.get("/clusters", params={"cluster": "2"})).text

    start = page.index("cl-controls")
    controls = page[start : page.index("</nav>", start)]
    links = re.findall(r'href="([^"]+)"', controls)
    assert links
    assert all("cluster=" not in link for link in links)


async def test_labels_json_has_no_metrics(client: AsyncClient, space: Space) -> None:
    await join(client)

    body = (await client.get("/api/clusters/labels", params={"algo": "hdbscan"})).json()

    assert set(body) == {"labels", "legend", "noise"}
    assert body["noise"] == SMALL
    assert body["legend"] == [{"name": "Група 0 hdbscan", "count": BIG + 1}]


async def test_map_json_shape(client: AsyncClient, space: Space) -> None:
    await join(client)

    body = (await client.get("/api/clusters/map")).json()

    assert set(body) == {"ids", "row", "x", "y", "title", "thumb"}
    assert len({len(values) for values in body.values()}) == 1


async def test_clusters_requires_onboarding(client: AsyncClient, space: Space) -> None:
    await sign_up(client)

    response = await client.get("/clusters")

    assert response.headers["location"] == "/onboarding"


async def test_odd_numbers_fall_back(client: AsyncClient, space: Space) -> None:
    await join(client)

    for value in ("--1", "²", "1.5"):
        response = await client.get(
            "/clusters", params={"k": value, "cluster": value, "page": value}
        )
        assert response.status_code == 200


async def test_hero_shows_a_typical_work_per_cluster(client: AsyncClient, space: Space) -> None:
    await join(client)

    page = (await client.get("/clusters")).text

    art = page[
        page.index('class="hero-art"') : page.index("</div>", page.index('class="hero-art"'))
    ]
    assert art.count("<img") == 8
    assert "--c1" in art and "--c8" in art


async def test_sections_are_divided_by_the_star_ornament(client: AsyncClient, space: Space) -> None:
    await join(client)

    page = (await client.get("/clusters")).text

    assert 'class="orn"' in page


async def test_map_has_a_reset_zoom_button(client: AsyncClient, space: Space) -> None:
    await join(client)

    page = (await client.get("/clusters")).text

    button = re.search(r"<button[^>]*data-zoom-reset[^>]*>", page)
    assert button is not None
    assert "hidden" in button.group(0)
    assert 'aria-label="Повернути початковий масштаб"' in button.group(0)


async def test_hall_cards_show_like_count(client: AsyncClient, space: Space) -> None:
    await join(client)
    first = hall_ids((await client.get("/clusters/works", params={"cluster": "0"})).text)[0]
    await client.put(f"/api/artworks/{first}/reaction", json={"value": "like"})

    hall = (await client.get("/clusters/works", params={"cluster": "0"})).text

    counter = re.search(rf'data-likes-for="{first}"[^>]*>', hall)
    assert counter is not None and "hidden" not in counter.group(0)
    assert 'aria-label="Подобається: 1"' in counter.group(0)
