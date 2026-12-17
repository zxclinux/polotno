import re
from collections.abc import AsyncIterator
from typing import Any

import numpy as np
import pytest
from fastapi import FastAPI
from httpx import AsyncClient
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from sqlalchemy.ext.asyncio import AsyncSession

from app.features.quizzes.exceptions import GeneratorUnavailableError
from app.features.quizzes.models import Quiz
from app.features.quizzes.tools import agent_engine
from app.ml.embeddings import Embeddings
from tests.conftest import Catalog, DatabaseUnderTest
from tests.fakes import ToolCallingFake
from tests.helpers import join


def planner(catalog: Catalog, ids: list[int]) -> BaseChatModel:
    calls = [
        ("find_entities", {"query": catalog.artists[0].name_uk}),
        (
            "QuizPlan",
            {
                "title": "Тест про художника",
                "level": "intermediate",
                "count": 5,
                "items": [{"kind": "author", "artwork_id": i} for i in ids],
            },
        ),
    ]
    messages = [
        AIMessage(content="", tool_calls=[{"name": n, "args": a, "id": f"c{i}"}])
        for i, (n, a) in enumerate(calls)
    ]
    return ToolCallingFake(messages=iter(messages))


@pytest.fixture
async def generator(started_app: FastAPI, catalog: Catalog) -> AsyncIterator[dict[str, Any]]:
    state = started_app.state
    shipped = state.agent_engine, state.quiz_model, state.fame, state.embeddings
    ids = np.array(sorted(w.id for w in catalog.works), dtype=np.int64)
    clip = np.random.default_rng(1).normal(size=(len(ids), 4)).astype(np.float32)
    clip /= np.linalg.norm(clip, axis=1, keepdims=True)
    url = DatabaseUnderTest().test_agent_database_url.get_secret_value()
    state.agent_engine = agent_engine(url)
    state.fame = {a.id: 0.5 for a in catalog.artists}
    state.embeddings = Embeddings(ids=ids, clip=clip, pca=clip)
    control: dict[str, Any] = {"ids": [w.id for w in catalog.works]}
    state.quiz_model = lambda: planner(catalog, control["ids"])
    yield control
    await state.agent_engine.dispose()
    state.agent_engine, state.quiz_model, state.fame, state.embeddings = shipped


def unavailable() -> BaseChatModel:
    raise GeneratorUnavailableError


async def ready_quiz(session: AsyncSession, catalog: Catalog) -> Quiz:
    questions = [
        {
            "type": "author",
            "prompt": "Хто автор цього твору?",
            "artwork_id": w.id,
            "image_n": w.image_n,
            "options": [{"label": a.name_uk} for a in catalog.artists[:4]],
            "correct": n,
        }
        for n, w in enumerate(catalog.works[:2])
    ]
    quiz = Quiz(
        user_id=None, title="Готовий тест", request="опис", level="beginner", questions=questions
    )
    session.add(quiz)
    await session.commit()
    return quiz


async def test_post_generates_and_redirects(
    client: AsyncClient, catalog: Catalog, generator: dict[str, Any]
) -> None:
    await join(client)

    response = await client.post("/tests", data={"request": "тест про художника"})
    play = await client.get(response.headers["location"])

    assert response.status_code == 303
    assert re.fullmatch(r"/tests/\d+", response.headers["location"])
    assert play.text.count('class="q"') == 5


async def test_generator_unavailable_message_when_no_key(
    client: AsyncClient, started_app: FastAPI, generator: dict[str, Any]
) -> None:
    await join(client)
    started_app.state.quiz_model = unavailable

    response = await client.post("/tests", data={"request": "тест"})

    assert response.status_code == 200
    assert "тимчасово недоступний" in response.text


async def test_result_rejects_bad_answers_and_foreign_quiz(
    client: AsyncClient, session: AsyncSession, catalog: Catalog, generator: dict[str, Any]
) -> None:
    quiz = await ready_quiz(session, catalog)
    await join(client)
    mine = (await client.post("/tests", data={"request": "тест"})).headers["location"]
    client.cookies.clear()
    await join(client)

    short = await client.post(f"/api/quizzes/{quiz.id}/result", json={"answers": [0]})
    out_of_range = await client.post(f"/api/quizzes/{quiz.id}/result", json={"answers": [0, 7]})
    foreign = await client.post(
        f"/api/quizzes/{mine.rsplit('/', 1)[1]}/result", json={"answers": [0] * 5}
    )
    ok = await client.post(f"/api/quizzes/{quiz.id}/result", json={"answers": [0, 1]})

    assert short.status_code == out_of_range.status_code == 422
    assert foreign.status_code == 404
    assert ok.json() == {"score": 2, "total": 2}


def test_tests_never_see_production_agent_or_a_real_key() -> None:
    from app.core.config import get_settings

    settings = get_settings()
    test_agent = DatabaseUnderTest().test_agent_database_url.get_secret_value()
    assert settings.openai_api_key is None
    assert settings.agent_database_url is not None
    assert settings.agent_database_url.get_secret_value() == test_agent
