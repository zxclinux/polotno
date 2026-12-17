import asyncio
from dataclasses import asdict
from typing import Any

from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool, tool
from langchain_openai import ChatOpenAI

from app.core.config import get_settings
from app.features.artworks.labels import ERAS, GENRE_LABELS, STYLE_LABELS
from app.features.quizzes import tools
from app.features.quizzes.exceptions import GeneratorUnavailableError
from app.features.quizzes.questions import Level
from app.features.quizzes.schemas import QuizPlan
from app.features.quizzes.tools import Entity, EntityKind, ToolContext

MODEL = "gpt-4.1-mini"
STEP_LIMIT = 30
TIME_LIMIT = 90
KINDS: tuple[EntityKind, ...] = ("artist", "style", "genre", "era")
SYSTEM_PROMPT = """You build art quizzes from one museum catalog of Ukrainian art.
The user writes in Ukrainian: a topic, maybe a level and a number of questions.
1. Call find_entities with short queries (a surname, a style, a genre, an era like "XIX ст.").
   Expand broad ideas (e.g. avant-garde, folk art) into several concrete style queries.
2. Call pick_works with the entity keys you want, the level and the question count.
3. Answer with QuizPlan: a short Ukrainian title naming the topic (no facts), the level
   (beginner / intermediate / advanced; intermediate if unsaid), count (5-15, 8 if unsaid)
   and items: works from pick_works with a question kind each. Mix kinds; use "era" only for
   works that have an era; use "work_by_artist" for well-known artists.
Use only artwork ids returned by pick_works. If nothing matches, return QuizPlan with no items.
"""


def default_model() -> BaseChatModel:
    settings = get_settings()
    if settings.openai_api_key is None or settings.agent_database_url is None:
        raise GeneratorUnavailableError
    return ChatOpenAI(model=MODEL, api_key=settings.openai_api_key, timeout=60, max_retries=1)


def _known(kind: EntityKind, key: str) -> bool:
    if kind == "artist":
        return key.isdigit()
    if kind == "style":
        return key in STYLE_LABELS
    if kind == "genre":
        return key in GENRE_LABELS
    return key in ERAS


def parse_entities(keys: list[str]) -> list[Entity]:
    """Entities named by the model; keys the catalog doesn't know are dropped."""
    entities = []
    for key in keys:
        name, _, value = key.partition(":")
        entities += [Entity(k, value, "") for k in KINDS if k == name and _known(k, value)]
    return entities


def build_tools(ctx: ToolContext) -> list[BaseTool]:
    @tool
    async def find_entities(query: str) -> list[dict[str, str]]:
        """Find catalog artists, styles, genres and eras matching a short query.

        Returns items with kind, key and label; pass "kind:key" strings to pick_works.
        """
        return [asdict(entity) for entity in await tools.find_entities(ctx.conn, query)]

    @tool
    async def pick_works(entities: list[str], level: Level, count: int) -> list[dict[str, Any]]:
        """Pick works with images for the given "kind:key" entities and level.

        Returns artwork_id, title, artist, style and era for each candidate.
        """
        facts = await tools.pick_works(ctx.conn, parse_entities(entities), level, count, ctx.fame)
        return [asdict(fact) for fact in facts]

    return [find_entities, pick_works]


async def plan_quiz(model: BaseChatModel, ctx: ToolContext, request: str) -> QuizPlan:
    agent = create_agent(
        model,
        build_tools(ctx),
        system_prompt=SYSTEM_PROMPT,
        response_format=ToolStrategy(QuizPlan),
    )
    async with asyncio.timeout(TIME_LIMIT):
        state = await agent.ainvoke(
            {"messages": [{"role": "user", "content": request}]},
            config={"recursion_limit": STEP_LIMIT},
        )
    plan: QuizPlan = state["structured_response"]
    return plan
