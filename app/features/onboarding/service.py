from sqlalchemy.ext.asyncio import AsyncSession

from app.features.auth.models import User


async def save_answers(session: AsyncSession, user: User, answers: list[str]) -> None:
    user.profile.taste_answers = answers
    user.profile.onboarding_completed = True
    await session.commit()
