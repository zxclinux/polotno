"""Hypothesis Г2: the LangChain quiz agent against a template generator, on fixed requests.

The template generator reads the request in one structured LLM answer (no tool loop) and then
uses the same catalog tools and question templates. Nothing is written to the database.
Needs OPENAI_API_KEY and AGENT_DATABASE_URL in .env.local.

    uv run python -m scripts.eval_quizzes
"""

import asyncio
import time
from dataclasses import dataclass
from itertools import cycle
from typing import get_args

import numpy as np
import pandas as pd
from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncConnection

from app.core.config import get_settings
from app.features.artworks.labels import era_of, terms
from app.features.artworks.models import Artwork
from app.features.quizzes.agent import default_model, plan_quiz
from app.features.quizzes.questions import Level, Question, QuestionType
from app.features.quizzes.schemas import PlanItem, QuizPlan
from app.features.quizzes.service import AGENT_FAILURES, build_questions
from app.features.quizzes.tools import (
    ToolContext,
    agent_engine,
    artist_fame,
    find_entities,
    pick_works,
)
from app.ml.embeddings import load_embeddings
from app.ml.popularity import load_popularity

KINDS: tuple[QuestionType, ...] = get_args(QuestionType)


@dataclass(frozen=True)
class EvalCase:
    request: str
    level: Level
    count: int
    expected: frozenset[str]


@dataclass(frozen=True)
class CaseResult:
    generator: str
    requested: int  # what the generator planned; validity divides by it
    questions: list[Question]
    used: set[str]
    expected: set[str]
    difficulty: float
    seconds: float


def case(request: str, level: Level, count: int, *expected: str) -> EvalCase:
    return EvalCase(request, level, count, frozenset(expected))


EVAL_CASES = [
    case("Тест початкового рівня про Айвазовського", "beginner", 8, "genre:marina"),
    case("Хочу 10 питань про реалізм", "intermediate", 10, "style:Realism"),
    case("Складний тест про кубофутуризм", "advanced", 8, "style:Cubo-Futurism"),
    case("Тест про пейзаж XIX століття", "intermediate", 8, "genre:landscape", "era:xix"),
    case("Портрети середнього рівня", "intermediate", 8, "genre:portrait"),
    case("Тест про експресіонізм", "intermediate", 8, "style:Expressionism"),
    case("Легкий тест про імпресіонізм", "beginner", 6, "style:Impressionism"),
    case("Тест про модерн", "intermediate", 10, "style:Art Nouveau (Modern)"),
    case("Марина, складний рівень", "advanced", 8, "genre:marina"),
    case("Тест про наївне мистецтво", "intermediate", 8, "style:Naïve Art (Primitivism)"),
    case("Супрематизм для початківців", "beginner", 6, "style:Suprematism"),
    case("Мистецтво 1920-х", "intermediate", 10, "era:xx-early"),
    case("Тест про релігійний живопис", "intermediate", 8, "genre:religious painting"),
    case("Абстракція, складний рівень", "advanced", 8, "genre:abstract"),
    case("Тест про натюрморти", "beginner", 8, "genre:still life"),
    case("Мистецтво XXI століття", "intermediate", 8, "era:xxi"),
    case("Жанровий живопис середнього рівня", "intermediate", 8, "genre:genre painting"),
    case("Символізм", "intermediate", 8, "style:Symbolism"),
    case("Романтизм для початківців", "beginner", 8, "style:Romanticism"),
    case("Твори XVII-XVIII століть", "advanced", 6, "era:xvii-xviii"),
]


class TemplateRequest(BaseModel):
    """One-shot reading of a quiz request: what to search for, level and size."""

    queries: list[str] = Field(description="Short catalog search queries for the topic")
    level: Level
    count: int = Field(ge=5, le=15)


async def template_plan(model: BaseChatModel, ctx: ToolContext, request: str) -> QuizPlan:
    parsed = TemplateRequest.model_validate(
        await model.with_structured_output(TemplateRequest).ainvoke(request)
    )
    entities = [e for query in parsed.queries for e in await find_entities(ctx.conn, query)]
    facts = await pick_works(ctx.conn, entities, parsed.level, parsed.count, ctx.fame)
    items = [PlanItem(kind=kind, artwork_id=f.artwork_id) for f, kind in zip(facts, cycle(KINDS))]
    return QuizPlan(title="Шаблонний тест", level=parsed.level, count=parsed.count, items=items)


async def used_keys(conn: AsyncConnection, questions: list[Question]) -> tuple[set[str], list[int]]:
    ids = [q.get("artwork_id") or q["options"][q["correct"]]["artwork_id"] for q in questions]
    rows = await conn.execute(
        select(Artwork.artist_id, Artwork.style, Artwork.genre, Artwork.year).where(
            Artwork.id.in_(ids)
        )
    )
    keys: set[str] = set()
    artists = []
    for artist_id, style, genre, year in rows:
        artists.append(artist_id)
        keys.add(f"artist:{artist_id}")
        keys |= {f"style:{t}" for t in terms(style)} if style else set()
        keys |= {f"genre:{t}" for t in terms(genre)} if genre else set()
        era = era_of(year)
        keys |= {f"era:{era}"} if era else set()
    return keys, artists


def level_share(level: Level, artists: list[int], fame: dict[int, float]) -> float:
    """Share of question authors whose fame fits the requested level (catalog-wide cut-offs)."""
    if not artists:
        return 0.0
    if level == "intermediate":
        return 1.0
    values = np.array(list(fame.values()))
    if level == "beginner":
        cut = float(np.quantile(values, 0.75))
        return float(np.mean([fame.get(a, 0.0) >= cut for a in artists]))
    cut = float(np.median(values))
    return float(np.mean([fame.get(a, 0.0) <= cut for a in artists]))


def metrics(results: list[CaseResult]) -> pd.DataFrame:
    rows = [
        {
            "generator": r.generator,
            "validity": len(r.questions) / r.requested,
            "coverage": len(r.used & r.expected) / len(r.expected),
            "difficulty": r.difficulty,
            "types": len({q["type"] for q in r.questions}) / len(KINDS),
            "seconds": r.seconds,
        }
        for r in results
    ]
    return pd.DataFrame(rows).groupby("generator").mean()


async def main() -> None:
    agent_url = get_settings().agent_database_url
    if agent_url is None:
        raise SystemExit("AGENT_DATABASE_URL is not set")
    model = default_model()
    embeddings = load_embeddings()
    engine = agent_engine(agent_url.get_secret_value())
    results: list[CaseResult] = []
    async with engine.connect() as conn:
        fame = await artist_fame(conn, load_popularity(embeddings.ids))
        ctx = ToolContext(conn, fame, embeddings)
        for item in EVAL_CASES:
            for name, planner in (("agent", plan_quiz), ("template", template_plan)):
                started = time.perf_counter()
                try:
                    quiz_plan = await planner(model, ctx, item.request)
                except AGENT_FAILURES:
                    quiz_plan = QuizPlan(title="-", level=item.level, count=item.count, items=[])
                questions = await build_questions(ctx, quiz_plan)
                seconds = time.perf_counter() - started
                keys, artists = await used_keys(conn, questions)
                share = level_share(item.level, artists, fame)
                results.append(
                    CaseResult(
                        name, quiz_plan.count, questions, keys, set(item.expected), share, seconds
                    )
                )
                print(f"{name}: {item.request} -> {len(questions)}/{item.count}", flush=True)
    await engine.dispose()
    print(metrics(results).round(3).to_string())


if __name__ == "__main__":
    asyncio.run(main())
