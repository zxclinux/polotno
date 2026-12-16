from collections.abc import Sequence
from typing import Any

import httpx
import numpy as np
import openai
import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import Runnable
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncSession

from app.features.auth.models import Profile, User
from app.features.quizzes.exceptions import (
    GenerationLimitError,
    GeneratorUnavailableError,
    InvalidAnswersError,
    NotEnoughQuestionsError,
    QuizNotFoundError,
    TopicNotFoundError,
)
from app.features.quizzes.models import Quiz, QuizGeneration
from app.features.quizzes.service import (
    check_limit,
    generate,
    playable,
    score,
    visible_quiz,
)
from app.features.quizzes.tools import ToolContext
from app.ml.embeddings import Embeddings
from tests.conftest import Catalog
from tests.helpers import new_email


class ToolCallingFake(GenericFakeChatModel):
    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> Runnable[Any, Any]:
        return self


class BrokenModel(ToolCallingFake):
    async def _agenerate(self, *args: Any, **kwargs: Any) -> Any:
        raise openai.APIConnectionError(request=httpx.Request("POST", "https://api.openai.com"))


def scripted(*calls: tuple[str, dict[str, Any]]) -> BaseChatModel:
    messages = [
        AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"call-{n}"}])
        for n, (name, args) in enumerate(calls)
    ]
    return ToolCallingFake(messages=iter(messages))


def plan(catalog: Catalog, artwork_ids: list[int], count: int = 5) -> BaseChatModel:
    artist = catalog.artists[0]
    return scripted(
        ("find_entities", {"query": artist.name_uk}),
        (
            "pick_works",
            {"entities": [f"artist:{artist.id}"], "level": "intermediate", "count": count},
        ),
        (
            "QuizPlan",
            {
                "title": "Тест про художника",
                "level": "intermediate",
                "count": count,
                "items": [{"kind": "author", "artwork_id": i} for i in artwork_ids],
            },
        ),
    )


def context(conn: AsyncConnection, catalog: Catalog) -> ToolContext:
    ids = np.array(sorted(w.id for w in catalog.works), dtype=np.int64)
    rng = np.random.default_rng(0)
    clip = rng.normal(size=(len(ids), 4)).astype(np.float32)
    clip /= np.linalg.norm(clip, axis=1, keepdims=True)
    return ToolContext(
        conn=conn,
        fame={a.id: 0.5 for a in catalog.artists},
        embeddings=Embeddings(ids=ids, clip=clip, pca=clip),
    )


async def member(session: AsyncSession) -> int:
    user = User(email=new_email(), name="Анна", password_hash="x" * 60, profile=Profile())
    session.add(user)
    await session.commit()
    return user.id


async def test_agent_plan_becomes_valid_quiz(
    session: AsyncSession, agent_conn: AsyncConnection, catalog: Catalog
) -> None:
    user_id = await member(session)
    ids = [w.id for w in catalog.works]

    quiz = await generate(
        session, context(agent_conn, catalog), plan(catalog, ids), user_id, "тест"
    )

    assert quiz.id is not None and quiz.user_id == user_id
    assert len(quiz.questions) == 5
    assert {q["artwork_id"] for q in quiz.questions} == set(ids)
    attempt = await session.scalar(select(QuizGeneration).where(QuizGeneration.user_id == user_id))
    assert attempt is not None and attempt.ok


async def test_invalid_plan_items_are_dropped_and_too_few_raise(
    session: AsyncSession, agent_conn: AsyncConnection, catalog: Catalog
) -> None:
    user_id = await member(session)
    ids = [catalog.works[0].id, -1, -2, -3, -4]

    with pytest.raises(NotEnoughQuestionsError):
        await generate(session, context(agent_conn, catalog), plan(catalog, ids), user_id, "тест")


async def test_unknown_topic_raises_topic_not_found(
    session: AsyncSession, agent_conn: AsyncConnection, catalog: Catalog
) -> None:
    user_id = await member(session)

    with pytest.raises(TopicNotFoundError):
        await generate(session, context(agent_conn, catalog), plan(catalog, []), user_id, "тест")


async def test_limit_counts_failed_attempts(session: AsyncSession) -> None:
    user_id = await member(session)
    session.add_all([QuizGeneration(user_id=user_id, ok=n % 2 == 0) for n in range(10)])
    await session.commit()

    with pytest.raises(GenerationLimitError):
        await check_limit(session, user_id)


async def test_model_error_is_generator_unavailable_and_recorded_failed(
    session: AsyncSession, agent_conn: AsyncConnection, catalog: Catalog
) -> None:
    user_id = await member(session)

    with pytest.raises(GeneratorUnavailableError):
        await generate(
            session, context(agent_conn, catalog), BrokenModel(messages=iter([])), user_id, "тест"
        )

    attempt = await session.scalar(select(QuizGeneration).where(QuizGeneration.user_id == user_id))
    assert attempt is not None and attempt.ok is False


def two_questions(catalog: Catalog) -> list[dict[str, Any]]:
    return [
        {
            "type": "author",
            "prompt": "?",
            "artwork_id": w.id,
            "image_n": 1,
            "options": [],
            "correct": c,
        }
        for w, c in zip(catalog.works[:2], (1, 2), strict=True)
    ]


async def test_score_is_computed_on_server(session: AsyncSession, catalog: Catalog) -> None:
    user_id = await member(session)
    quiz = Quiz(
        user_id=user_id, title="t", request="r", level="beginner", questions=two_questions(catalog)
    )
    session.add(quiz)
    await session.commit()

    result = await score(session, quiz, user_id, [1, 0])

    assert result.score == 1
    with pytest.raises(InvalidAnswersError):
        await score(session, quiz, user_id, [1])
    with pytest.raises(InvalidAnswersError):
        await score(session, quiz, user_id, [1, 4])


async def test_other_users_quiz_is_not_visible(session: AsyncSession) -> None:
    owner, other = await member(session), await member(session)
    mine = Quiz(user_id=owner, title="t", request="r", level="beginner", questions=[])
    ready = Quiz(user_id=None, title="t", request="r", level="beginner", questions=[])
    session.add_all([mine, ready])
    await session.commit()

    assert (await visible_quiz(session, ready.id, other)).id == ready.id
    with pytest.raises(QuizNotFoundError):
        await visible_quiz(session, mine.id, other)


async def test_ready_quiz_question_with_missing_artwork_is_skipped(
    session: AsyncSession, catalog: Catalog
) -> None:
    present = catalog.works[0]
    questions = [
        {
            "type": "author",
            "prompt": "?",
            "artwork_id": present.id,
            "image_n": 1,
            "options": [],
            "correct": 0,
        },
        {
            "type": "author",
            "prompt": "?",
            "artwork_id": -5,
            "image_n": 1,
            "options": [],
            "correct": 0,
        },
        {
            "type": "work_by_artist",
            "prompt": "?",
            "options": [{"label": "x", "artwork_id": -6, "image_n": 1}],
            "correct": 0,
        },
    ]
    quiz = Quiz(user_id=None, title="t", request="r", level="beginner", questions=questions)

    assert [q.get("artwork_id") for q in await playable(session, quiz)] == [present.id]


async def test_unknown_entity_keys_from_the_model_are_ignored(
    session: AsyncSession, agent_conn: AsyncConnection, catalog: Catalog
) -> None:
    user_id = await member(session)
    ids = [w.id for w in catalog.works]
    model = scripted(
        (
            "pick_works",
            {
                "entities": [f"era:1900{chr(0x2013)}1949", "artist:abc", "style:Nope", "x"],
                "level": "beginner",
                "count": 5,
            },
        ),
        (
            "QuizPlan",
            {
                "title": "Т",
                "level": "intermediate",
                "count": 5,
                "items": [{"kind": "author", "artwork_id": i} for i in ids],
            },
        ),
    )

    quiz = await generate(session, context(agent_conn, catalog), model, user_id, "тест")

    assert len(quiz.questions) == 5


class LoopingModel(ToolCallingFake):
    async def _agenerate(self, *args: Any, **kwargs: Any) -> Any:
        from langchain_core.outputs import ChatGeneration, ChatResult

        call = {"name": "find_entities", "args": {"query": "a"}, "id": "loop"}
        message = AIMessage(content="", tool_calls=[call])
        return ChatResult(generations=[ChatGeneration(message=message)])


async def test_looping_agent_is_stopped_and_reported_unavailable(
    session: AsyncSession, agent_conn: AsyncConnection, catalog: Catalog
) -> None:
    user_id = await member(session)

    with pytest.raises(GeneratorUnavailableError):
        await generate(
            session, context(agent_conn, catalog), LoopingModel(messages=iter([])), user_id, "тест"
        )


async def test_attempt_is_recorded_before_the_agent_runs(
    session: AsyncSession, agent_conn: AsyncConnection, catalog: Catalog
) -> None:
    user_id = await member(session)
    seen: list[int] = []

    class Spy(LoopingModel):
        async def _agenerate(self, *args: Any, **kwargs: Any) -> Any:
            from app.core.db import SessionFactory

            async with SessionFactory() as other:
                seen.append(
                    await other.scalar(
                        select(func.count()).where(QuizGeneration.user_id == user_id)
                    )
                    or 0
                )
            raise openai.APIConnectionError(request=httpx.Request("POST", "https://api.openai.com"))

    with pytest.raises(GeneratorUnavailableError):
        await generate(
            session, context(agent_conn, catalog), Spy(messages=iter([])), user_id, "тест"
        )

    assert seen == [1]
