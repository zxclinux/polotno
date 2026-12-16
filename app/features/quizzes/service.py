from collections.abc import Sequence
from datetime import UTC, datetime, timedelta

import openai
from langchain.agents.structured_output import StructuredOutputError
from langchain_core.language_models import BaseChatModel
from langgraph.errors import GraphRecursionError
from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from app.features.artworks.models import Artwork
from app.features.quizzes.agent import plan_quiz
from app.features.quizzes.exceptions import (
    GenerationLimitError,
    GeneratorUnavailableError,
    InvalidAnswersError,
    NotEnoughQuestionsError,
    QuizNotFoundError,
    TopicNotFoundError,
)
from app.features.quizzes.models import Quiz, QuizGeneration, QuizResult
from app.features.quizzes.questions import OPTIONS, Question, build_question
from app.features.quizzes.schemas import QuizPlan
from app.features.quizzes.tools import ToolContext, facts_for, make_distractors

DAILY_LIMIT = 10
AGENT_FAILURES = (
    openai.OpenAIError,
    GraphRecursionError,
    StructuredOutputError,
    TimeoutError,
    SQLAlchemyError,
)
MY_QUIZZES = 10


async def check_limit(session: AsyncSession, user_id: int) -> None:
    since = datetime.now(UTC) - timedelta(days=1)
    used = await session.scalar(
        select(func.count())
        .select_from(QuizGeneration)
        .where(QuizGeneration.user_id == user_id, QuizGeneration.created_at >= since)
    )
    if used is not None and used >= DAILY_LIMIT:
        raise GenerationLimitError


async def build_questions(ctx: ToolContext, plan: QuizPlan) -> list[Question]:
    facts = await facts_for(ctx.conn, [item.artwork_id for item in plan.items])
    questions: list[Question] = []
    used: set[int] = set()
    for item in plan.items:
        target = facts.get(item.artwork_id)
        if target is None or target.artwork_id in used:
            continue
        distractors = await make_distractors(
            ctx.conn, target, item.kind, plan.level, ctx.embeddings
        )
        question = build_question(item.kind, target, distractors)
        if question is not None:
            questions.append(question)
            used.add(target.artwork_id)
        if len(questions) == plan.count:
            break
    return questions


async def generate(
    session: AsyncSession,
    ctx: ToolContext,
    model: BaseChatModel,
    user_id: int | None,
    request: str,
) -> Quiz:
    """Plan with the agent, build and check questions in code, save the quiz.

    A user's attempt is committed before the agent runs, so parallel requests all count
    toward the daily limit; it is marked ok only when the quiz is saved.
    """
    attempt = QuizGeneration(user_id=user_id, ok=False) if user_id is not None else None
    if attempt is not None:
        session.add(attempt)
        await session.commit()
    try:
        try:
            plan = await plan_quiz(model, ctx, request)
        except AGENT_FAILURES as error:
            raise GeneratorUnavailableError from error
        if not plan.items:
            raise TopicNotFoundError
        questions = await build_questions(ctx, plan)
        if len(questions) * 2 < plan.count:
            raise NotEnoughQuestionsError
        quiz = Quiz(
            user_id=user_id,
            title=plan.title,
            request=request,
            level=plan.level,
            questions=questions,
        )
        session.add(quiz)
        if attempt is not None:
            attempt.ok = True
        await session.commit()
        return quiz
    finally:
        await session.rollback()


def _artwork_ids(question: Question) -> set[int]:
    ids = {option["artwork_id"] for option in question["options"] if option.get("artwork_id")}
    return ids | ({question["artwork_id"]} if "artwork_id" in question else set())


async def playable(session: AsyncSession, quiz: Quiz) -> list[Question]:
    """The quiz's questions whose works are still in the catalog."""
    wanted = set().union(*(_artwork_ids(q) for q in quiz.questions))
    present = set(await session.scalars(select(Artwork.id).where(Artwork.id.in_(wanted))))
    return [q for q in quiz.questions if _artwork_ids(q) <= present]


async def score(
    session: AsyncSession, quiz: Quiz, user_id: int, answers: Sequence[int]
) -> QuizResult:
    questions = await playable(session, quiz)
    if len(answers) != len(questions) or any(not 0 <= a < OPTIONS for a in answers):
        raise InvalidAnswersError
    points = sum(a == q["correct"] for a, q in zip(answers, questions, strict=True))
    result = QuizResult(quiz_id=quiz.id, user_id=user_id, answers=list(answers), score=points)
    session.add(result)
    await session.commit()
    return result


async def visible_quiz(session: AsyncSession, quiz_id: int, user_id: int) -> Quiz:
    quiz = await session.get(Quiz, quiz_id)
    if quiz is None or quiz.user_id not in (None, user_id):
        raise QuizNotFoundError
    return quiz


async def ready_quizzes(session: AsyncSession) -> list[Quiz]:
    return list(await session.scalars(select(Quiz).where(Quiz.user_id.is_(None)).order_by(Quiz.id)))


async def my_quizzes(session: AsyncSession, user_id: int) -> list[Quiz]:
    rows = await session.scalars(
        select(Quiz).where(Quiz.user_id == user_id).order_by(Quiz.id.desc()).limit(MY_QUIZZES)
    )
    return list(rows)
