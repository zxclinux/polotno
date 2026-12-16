from typing import Any
from uuid import uuid4

import numpy as np
from langchain_core.language_models import BaseChatModel
from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncSession

from app.features.quizzes.models import Quiz
from app.features.quizzes.tools import ToolContext
from app.ml.embeddings import Embeddings
from scripts.eval_quizzes import CaseResult, metrics
from scripts.seed_quizzes import seed
from tests.conftest import Catalog
from tests.test_quiz_service import plan


def context(conn: AsyncConnection, catalog: Catalog) -> ToolContext:
    ids = np.array(sorted(w.id for w in catalog.works), dtype=np.int64)
    clip = np.random.default_rng(2).normal(size=(len(ids), 4)).astype(np.float32)
    clip /= np.linalg.norm(clip, axis=1, keepdims=True)
    fame = {a.id: 0.5 for a in catalog.artists}
    return ToolContext(conn=conn, fame=fame, embeddings=Embeddings(ids=ids, clip=clip, pca=clip))


async def test_seed_is_idempotent_by_title(
    session: AsyncSession, agent_conn: AsyncConnection, catalog: Catalog
) -> None:
    title = f"Тест {uuid4().hex[:8]}"
    ids = [w.id for w in catalog.works]

    def model() -> BaseChatModel:
        return plan(catalog, ids)

    await seed(session, context(agent_conn, catalog), model, [(title, "тест")])
    await seed(session, context(agent_conn, catalog), model, [(title, "тест")])

    stored = await session.scalar(
        select(func.count()).where(Quiz.title == title, Quiz.user_id.is_(None))
    )
    assert stored == 1
    await session.execute(delete(Quiz).where(Quiz.title == title))
    await session.commit()


def question(kind: str) -> dict[str, Any]:
    return {"type": kind}


def test_metrics_on_hand_made_results() -> None:
    results = [
        CaseResult(
            "agent",
            4,
            [question("author"), question("style")],
            {"artist:1", "style:Realism"},
            {"artist:1", "style:Realism"},
            1.0,
            2.0,
        ),
        CaseResult(
            "agent",
            4,
            [question("author"), question("author")],
            {"artist:2"},
            {"artist:2", "era:xix"},
            0.5,
            4.0,
        ),
        CaseResult(
            "template",
            4,
            [question("author")],
            {"artist:1"},
            {"artist:1", "style:Realism"},
            0.0,
            1.0,
        ),
    ]

    table = metrics(results)

    agent, template = table.loc["agent"], table.loc["template"]
    assert agent["validity"] == 0.5
    assert agent["coverage"] == 0.75
    assert agent["difficulty"] == 0.75
    assert agent["types"] == 0.375
    assert agent["seconds"] == 3.0
    assert template["validity"] == 0.25 and template["coverage"] == 0.5
