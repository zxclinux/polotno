import re
from collections.abc import AsyncIterator, Callable
from typing import Any

import pytest
from fastapi import FastAPI
from httpx import AsyncClient
from langchain_core.language_models import BaseChatModel

from tests.conftest import Catalog
from tests.fakes import scripted
from tests.helpers import join

Reply = Callable[..., None]


@pytest.fixture
async def curator(started_app: FastAPI) -> AsyncIterator[Reply]:
    """Makes every curator turn answer with the given CuratorReply arguments."""
    state = started_app.state
    saved = state.chat_model

    def answer(
        text: str = "Ось.", calls: tuple[tuple[str, dict[str, Any]], ...] = (), **reply: Any
    ) -> None:
        def model() -> BaseChatModel:
            return scripted(*calls, ("CuratorReply", {"text": text, **reply}))

        state.chat_model = model

    answer()
    yield answer
    state.chat_model = saved


async def start(client: AsyncClient, message: str = "Привіт") -> dict[str, Any]:
    response = await client.post("/api/chat", json={"message": message})
    assert response.status_code == 200, response.text
    body: dict[str, Any] = response.json()
    return body


async def test_api_creates_conversation_and_returns_reply(
    client: AsyncClient, curator: Reply, catalog: Catalog
) -> None:
    await join(client)
    artist, work = catalog.artists[0], catalog.works[0]
    curator(
        "Ось твір.",
        calls=(("search_works", {"entities": [f"artist:{artist.id}"]}),),
        artwork_ids=[work.id],
    )

    body = await start(client, "Покажи твори")

    assert body["conversation"]["title"] == "Покажи твори"
    assert body["reply"]["text"] == "Ось твір." and body["reply"]["suggest_tests"] is False
    assert body["reply"]["artworks"][0] == {
        "id": work.id,
        "title": work.title,
        "artist": artist.name_uk,
        "year": work.year,
        "style": "Романтизм",
        "image_n": work.image_n,
    }


async def test_form_post_redirects_to_conversation(
    client: AsyncClient, curator: Reply, catalog: Catalog
) -> None:
    await join(client)
    artist, work = catalog.artists[0], catalog.works[0]
    curator(
        "Ось твір.",
        calls=(("search_works", {"entities": [f"artist:{artist.id}"]}),),
        artwork_ids=[work.id],
    )

    response = await client.post("/chat", data={"message": "Покажи твори"})

    assert response.status_code == 303
    location = response.headers["location"]
    assert re.fullmatch(r"/chat/\d+", location)
    page = (await client.get(location)).text
    assert "Покажи твори" in page and "Ось твір." in page
    assert f'href="/artworks/{work.id}"' in page
    assert re.search(rf'href="{location}"[^>]*aria-current="page"', page)

    follow = await client.post(location, data={"message": "Ще"})
    assert follow.status_code == 303 and follow.headers["location"] == location


async def test_foreign_conversation_404(client: AsyncClient, curator: Reply) -> None:
    await join(client)
    chat_id = (await start(client))["conversation"]["id"]
    await client.post("/logout")
    await join(client)

    assert (await client.get(f"/chat/{chat_id}")).status_code == 404
    api = await client.post("/api/chat", json={"message": "Привіт", "conversation_id": chat_id})
    assert api.status_code == 404
    assert (await client.post(f"/chat/{chat_id}", data={"message": "Привіт"})).status_code == 404
    assert (await client.post(f"/chat/{chat_id}/delete")).status_code == 404


async def test_unavailable_returns_503_with_conversation(
    client: AsyncClient, started_app: FastAPI
) -> None:
    await join(client)
    state = started_app.state
    engine, state.agent_engine = state.agent_engine, None
    try:
        response = await client.post("/api/chat", json={"message": "Привіт"})
    finally:
        state.agent_engine = engine

    assert response.status_code == 503
    assert isinstance(response.json()["conversation_id"], int)


async def test_message_html_is_escaped(client: AsyncClient, curator: Reply) -> None:
    await join(client)
    curator("<b>жирно</b>\n\nДругий абзац")
    chat_id = (await start(client, "<img src=x onerror=alert(1)>"))["conversation"]["id"]

    page = (await client.get(f"/chat/{chat_id}")).text

    assert "<img src=x" not in page and "&lt;img src=x onerror=alert(1)&gt;" in page
    assert "&lt;b&gt;жирно&lt;/b&gt;" in page
    assert "<p>Другий абзац</p>" in page
