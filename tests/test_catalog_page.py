import random
import re
from uuid import uuid4

import pytest
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from app.features.artworks.models import Artist, Artwork
from tests.helpers import sign_up


@pytest.fixture
async def marker(session: AsyncSession) -> str:
    """Commits two artworks findable by the returned marker (the app reads its own session)."""
    marker = uuid4().hex[:12]
    artist = Artist(name=f"A {marker}", wikiart_slug=marker, nationality="citizen")
    session.add(artist)
    await session.flush()
    session.add_all(
        [
            Artwork(
                artist_id=artist.id,
                title=f"{marker} краєвид",
                genre="landscape",
                style="Realism",
                year=1880,
                image_n=random.randint(10**8, 2 * 10**9),
                source="wikiart",
            ),
            Artwork(
                artist_id=artist.id, title=f"{marker} портрет", genre="portrait", source="wikiart"
            ),
        ]
    )
    await session.commit()
    return marker


@pytest.fixture
async def member(client: AsyncClient) -> AsyncClient:
    await sign_up(client)
    await client.post("/onboarding/skip")
    return client


async def test_home_redirects_to_catalog(client: AsyncClient) -> None:
    response = await client.get("/")

    assert response.status_code == 303
    assert response.headers["location"] == "/catalog"


async def test_catalog_requires_onboarding(client: AsyncClient) -> None:
    await sign_up(client)

    response = await client.get("/catalog")

    assert response.headers["location"] == "/onboarding"


async def test_skip_onboarding_opens_catalog(client: AsyncClient) -> None:
    await sign_up(client)

    skipped = await client.post("/onboarding/skip")
    catalog = await client.get("/catalog")

    assert skipped.status_code == 303
    assert skipped.headers["location"] == "/catalog"
    assert catalog.status_code == 200


async def test_onboarding_page_offers_skip(client: AsyncClient) -> None:
    await sign_up(client)

    response = await client.get("/onboarding")

    assert 'action="/onboarding/skip"' in response.text
    assert "Пропустити" in response.text


async def test_catalog_renders_cards_with_thumb_urls(member: AsyncClient, marker: str) -> None:
    response = await member.get("/catalog", params={"q": marker})

    assert response.status_code == 200
    assert "/artworks/thumb/" in response.text
    assert len(re.findall(r'href="/artworks/\d+"', response.text)) == 2
    assert "Знайдено 2 твори" in response.text


async def test_filter_pill_links_keep_other_params(member: AsyncClient, marker: str) -> None:
    response = await member.get("/catalog", params={"q": marker, "sort": "new"})

    hrefs = re.findall(r'href="(/catalog\?[^"]*genre=landscape[^"]*)"', response.text)
    assert hrefs
    assert f"q={marker}" in hrefs[0]
    assert "sort=new" in hrefs[0]
    assert "page=" not in hrefs[0]


async def test_empty_result_shows_reset_and_no_pager(member: AsyncClient) -> None:
    response = await member.get("/catalog", params={"q": uuid4().hex, "page": "5"})

    assert response.status_code == 200
    assert "Нічого не знайшли" in response.text
    assert 'href="/catalog"' in response.text
    assert 'class="pager"' not in response.text


async def test_genre_shown_in_ukrainian(member: AsyncClient, marker: str) -> None:
    response = await member.get("/catalog", params={"q": marker})

    assert "Пейзаж" in response.text
    assert ">landscape<" not in response.text


def section(html: str, start: str, end: str) -> str:
    tail = html[html.index(start) :]
    return tail[: tail.index(end)]


async def test_applied_filters_bar_removes_one_filter_at_a_time(
    member: AsyncClient, marker: str
) -> None:
    response = await member.get(
        "/catalog", params={"q": marker, "genre": "landscape", "era": "xix", "sort": "new"}
    )

    applied = section(response.text, 'class="applied"', "</div>")
    remove_genre = re.search(r'href="([^"]*)"[^>]*>\s*Пейзаж', applied)
    assert remove_genre is not None
    assert "genre=" not in remove_genre.group(1)
    assert "era=xix" in remove_genre.group(1)
    reset = re.search(r'href="([^"]*)"[^>]*>\s*Скинути все', applied)
    assert reset is not None
    assert "genre=" not in reset.group(1)
    assert "era=" not in reset.group(1)
    assert f"q={marker}" in reset.group(1)


async def test_active_filter_without_matches_stays_visible(
    member: AsyncClient, marker: str
) -> None:
    response = await member.get(
        "/catalog", params={"q": marker, "genre": "landscape", "era": "xxi"}
    )

    assert "Нічого не знайшли" in response.text
    assert "Пейзаж" in section(response.text, 'class="applied"', "</div>")


async def test_filter_button_shows_active_value(member: AsyncClient, marker: str) -> None:
    response = await member.get("/catalog", params={"q": marker, "genre": "landscape"})

    summary = section(response.text, 'id="filter-genre"', "</summary>")
    assert "Жанр" in summary
    assert "Пейзаж" in summary


async def test_no_applied_bar_without_filters(member: AsyncClient, marker: str) -> None:
    response = await member.get("/catalog", params={"q": marker})

    assert 'class="applied"' not in response.text


async def test_sort_is_a_dropdown_with_clear_labels(member: AsyncClient, marker: str) -> None:
    response = await member.get("/catalog", params={"q": marker, "sort": "old"})

    summary = section(response.text, 'id="filter-sort"', "</summary>")
    assert "Сортування" in summary
    assert "Спершу давніші" in summary
    links = section(response.text, 'aria-labelledby="filter-sort"', "</div>")
    assert re.search(r'href="[^"]*sort=title[^"]*"[^>]*>\s*<span>За назвою', links)
    assert re.search(r'aria-current="true"><span>Спершу давніші', links)
    assert "<select" not in response.text
