from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.features.auth.models import Profile, User
from app.features.quizzes.models import Quiz, QuizGeneration, QuizResult
from tests.helpers import new_email


async def test_quiz_round_trip(session: AsyncSession) -> None:
    user = User(email=new_email(), name="Анна", password_hash="x" * 60, profile=Profile())
    session.add(user)
    await session.flush()
    questions = [{"type": "author", "prompt": "Хто автор?", "options": [], "correct": 1}]
    quiz = Quiz(
        user_id=user.id, title="Марина", request="марина", level="beginner", questions=questions
    )
    session.add(quiz)
    await session.flush()
    session.add_all(
        [
            QuizResult(quiz_id=quiz.id, user_id=user.id, answers=[1], score=1),
            QuizGeneration(user_id=user.id, ok=False),
        ]
    )
    await session.flush()

    stored = await session.scalar(select(Quiz).where(Quiz.id == quiz.id))
    result = await session.scalar(select(QuizResult).where(QuizResult.quiz_id == quiz.id))
    attempt = await session.scalar(select(QuizGeneration).where(QuizGeneration.user_id == user.id))

    assert stored is not None and stored.questions == questions and stored.created_at is not None
    assert result is not None and result.answers == [1] and result.completed_at is not None
    assert attempt is not None and attempt.ok is False
