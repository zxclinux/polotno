"""Generate the three ready quizzes with the quiz agent and store them (user_id NULL).

Needs OPENAI_API_KEY and AGENT_DATABASE_URL in .env.local. Skips titles that already exist.

    uv run python -m scripts.seed_quizzes
"""

import asyncio
from collections.abc import Callable, Sequence

from langchain_core.language_models import BaseChatModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.db import SessionFactory
from app.features.quizzes.agent import default_model
from app.features.quizzes.models import Quiz
from app.features.quizzes.service import generate
from app.features.quizzes.tools import ToolContext, agent_engine, artist_fame
from app.ml.embeddings import load_embeddings
from app.ml.popularity import load_popularity

SEEDS = [
    (
        "Українська марина",
        "Тест початкового рівня на 8 питань про марину: море, кораблі, узбережжя, Айвазовський.",
    ),
    (
        "Наївне й народне мистецтво",
        "Тест середнього рівня на 10 питань про наївне мистецтво й примітивізм.",
    ),
    (
        "Український авангард",
        "Тест складного рівня на 12 питань про авангард: кубофутуризм, супрематизм, "
        "конструктивізм, футуризм.",
    ),
]


async def seed(
    session: AsyncSession,
    ctx: ToolContext,
    model: Callable[[], BaseChatModel],
    seeds: Sequence[tuple[str, str]],
) -> None:
    for title, request in seeds:
        exists = await session.scalar(
            select(Quiz.id).where(Quiz.title == title, Quiz.user_id.is_(None))
        )
        if exists is not None:
            print(f"skip: {title}")
            continue
        quiz = await generate(session, ctx, model(), None, request)
        quiz.title = title
        await session.commit()
        print(f"saved: {title} ({len(quiz.questions)} questions)")


async def main() -> None:
    agent_url = get_settings().agent_database_url
    if agent_url is None:
        raise SystemExit("AGENT_DATABASE_URL is not set")
    embeddings = load_embeddings()
    engine = agent_engine(agent_url.get_secret_value())
    async with SessionFactory() as session, engine.connect() as conn:
        fame = await artist_fame(conn, load_popularity(embeddings.ids))
        await seed(session, ToolContext(conn, fame, embeddings), default_model, SEEDS)
    await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())
