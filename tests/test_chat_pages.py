import re
from collections.abc import AsyncIterator, Callable
from typing import Any

import pytest
from fastapi import FastAPI
from httpx import AsyncClient
from langchain_core.language_models import BaseChatModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.features.chat.models import ChatMessage
from app.features.chat.service import DAILY_LIMIT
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


async def test_chat_requires_login(client: AsyncClient) -> None:
    response = await client.get("/chat")

    assert response.status_code == 303 and response.headers["location"] == "/login"


async def test_new_chat_shows_empty_state_and_chips(client: AsyncClient, curator: Reply) -> None:
    await join(client)

    page = (await client.get("/chat")).text

    assert "Запитай про мистецтво" in page
    assert page.count("data-chip") == 3
    assert '<footer class="foot">' not in page
    assert "Тут будуть твої розмови" in page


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


async def test_delete_hides_from_history(client: AsyncClient, curator: Reply) -> None:
    await join(client)
    chat_id = (await start(client, "Розмова на видалення"))["conversation"]["id"]

    response = await client.post(f"/chat/{chat_id}/delete")

    assert response.status_code == 303 and response.headers["location"] == "/chat"
    assert "Розмова на видалення" not in (await client.get("/chat")).text
    assert (await client.get(f"/chat/{chat_id}")).status_code == 404


async def test_api_validation(client: AsyncClient, curator: Reply) -> None:
    await join(client)

    assert (await client.post("/api/chat", json={"message": "   "})).status_code == 422
    assert (await client.post("/api/chat", json={"message": "а" * 1001})).status_code == 422


async def test_api_limit(client: AsyncClient, curator: Reply, session: AsyncSession) -> None:
    await join(client)
    chat_id = (await start(client))["conversation"]["id"]
    user_id = await session.scalar(
        select(ChatMessage.user_id).where(ChatMessage.conversation_id == chat_id)
    )
    assert user_id is not None
    session.add_all(
        ChatMessage(conversation_id=chat_id, user_id=user_id, role="user", content="x")
        for _ in range(DAILY_LIMIT - 1)
    )
    await session.commit()

    over = await client.post("/api/chat", json={"message": "Ще", "conversation_id": chat_id})

    assert over.status_code == 429
    assert over.json()["detail"]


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


async def test_page_when_unavailable_keeps_history(
    client: AsyncClient, curator: Reply, started_app: FastAPI
) -> None:
    await join(client)
    chat_id = (await start(client, "Стара розмова"))["conversation"]["id"]
    state = started_app.state
    engine, state.agent_engine = state.agent_engine, None
    try:
        page = (await client.get(f"/chat/{chat_id}")).text
    finally:
        state.agent_engine = engine

    assert "Стара розмова" in page and "Ось." in page
    assert "Куратор тимчасово недоступний" in page
    assert 'name="message"' not in page


async def test_message_html_is_escaped(client: AsyncClient, curator: Reply) -> None:
    await join(client)
    curator("<b>жирно</b>\n\nДругий абзац")
    chat_id = (await start(client, "<img src=x onerror=alert(1)>"))["conversation"]["id"]

    page = (await client.get(f"/chat/{chat_id}")).text

    assert "<img src=x" not in page and "&lt;img src=x onerror=alert(1)&gt;" in page
    assert "&lt;b&gt;жирно&lt;/b&gt;" in page
    assert "<p>Другий абзац</p>" in page


async def test_suggest_tests_link_survives_reload(client: AsyncClient, curator: Reply) -> None:
    await join(client)
    curator("Тести складає розділ «Тести».", suggest_tests=True)
    chat_id = (await start(client, "Склади тест"))["conversation"]["id"]

    page = (await client.get(f"/chat/{chat_id}")).text

    assert re.search(r'<a class="chat-tests" href="/tests">', page)


async def test_chat_page_loads_module_and_has_contract(client: AsyncClient, curator: Reply) -> None:
    await join(client)
    chat_id = (await start(client))["conversation"]["id"]

    page = (await client.get(f"/chat/{chat_id}")).text

    assert "/static/js/chat.js" in page
    assert re.search(
        rf'<form class="chat-composer"[^>]*data-chat data-conversation="{chat_id}"', page
    )
    assert re.search(r'data-thread role="log" aria-live="polite"', page)
    assert re.search(r'<details class="chat-drawer" open data-drawer>', page)
    assert "<template data-history-item>" in page


async def test_form_message_keeps_paragraphs(client: AsyncClient, curator: Reply) -> None:
    await join(client)

    response = await client.post("/chat", data={"message": "Перший\r\n\r\nДругий"})
    page = (await client.get(response.headers["location"])).text

    assert "<p>Перший</p><p>Другий</p>" in page
