from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.db import get_session
from app.features.auth.exceptions import NotAuthenticatedError, OnboardingRequiredError
from app.features.auth.models import User
from app.features.auth.service import get_user


async def current_user(
    request: Request, session: Annotated[AsyncSession, Depends(get_session)]
) -> User:
    user_id: int | None = request.state.user_id
    if user_id is None:
        raise NotAuthenticatedError
    user = await get_user(session, user_id)
    if user is None:
        raise NotAuthenticatedError
    return user


async def onboarded_user(user: Annotated[User, Depends(current_user)]) -> User:
    if not user.profile.onboarding_completed:
        raise OnboardingRequiredError
    return user


CurrentUser = Annotated[User, Depends(current_user)]
OnboardedUser = Annotated[User, Depends(onboarded_user)]
