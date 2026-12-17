from typing import Any

import numpy as np
from sqlalchemy.ext.asyncio import AsyncConnection

from app.features.chat.agent import run_turn
from app.features.chat.tools import ChatContext, TasteSummary
from app.ml.embeddings import Embeddings
from tests.conftest import Catalog
from tests.fakes import scripted


def context(conn: AsyncConnection, catalog: Catalog) -> ChatContext:
    ids = np.array(sorted(w.id for w in catalog.works), dtype=np.int64)
    clip = np.eye(len(ids), dtype=np.float32)
    return ChatContext(
        conn=conn,
        embeddings=Embeddings(ids=ids, clip=clip, pca=clip),
        fame={},
        scores=np.zeros(len(ids), dtype=np.float32),
        reacted=frozenset(),
        taste=TasteSummary(answers=[], likes=0, dislikes=0, recent_likes=[]),
    )


def reply(text: str, ids: list[int], suggest_tests: bool = False) -> tuple[str, dict[str, Any]]:
    return ("CuratorReply", {"text": text, "artwork_ids": ids, "suggest_tests": suggest_tests})


async def test_turn_shows_tool_results(agent_conn: AsyncConnection, catalog: Catalog) -> None:
    artist, work = catalog.artists[0], catalog.works[0]
    model = scripted(
        ("search_works", {"entities": [f"artist:{artist.id}"], "k": 5}),
        reply("Ось твір.", [work.id], suggest_tests=True),
    )

    result = await run_turn(model, context(agent_conn, catalog), [], "Покажи твори", set())

    assert result.shown == [work.id] and result.dropped == []
    assert result.called == ["search_works"]
    assert result.reply.text == "Ось твір." and result.reply.suggest_tests is True


async def test_turn_drops_invented_ids(agent_conn: AsyncConnection, catalog: Catalog) -> None:
    artist, work = catalog.artists[0], catalog.works[0]
    model = scripted(
        ("search_works", {"entities": [f"artist:{artist.id}"]}),
        reply("Ось.", [work.id, 999_999_999, work.id]),
    )

    result = await run_turn(model, context(agent_conn, catalog), [], "Покажи", set())

    assert result.shown == [work.id] and result.dropped == [999_999_999]


async def test_turn_keeps_known_ids_from_history(
    agent_conn: AsyncConnection, catalog: Catalog
) -> None:
    work = catalog.works[1]
    model = scripted(reply("Це той самий твір.", [work.id]))

    result = await run_turn(model, context(agent_conn, catalog), [], "А той?", {work.id})

    assert result.shown == [work.id] and result.called == []
