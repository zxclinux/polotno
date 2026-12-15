from typing import Annotated

from fastapi import APIRouter, Depends, Form, Request, status
from fastapi.responses import HTMLResponse, RedirectResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.db import get_session
from app.core.templates import templates
from app.features.auth.dependencies import CurrentUser
from app.features.auth.service import complete_onboarding
from app.features.onboarding.options import STEPS
from app.features.onboarding.schemas import OnboardingForm
from app.features.onboarding.service import save_answers

router = APIRouter()

Session = Annotated[AsyncSession, Depends(get_session)]


@router.get("/onboarding", response_class=HTMLResponse)
async def onboarding(request: Request, user: CurrentUser) -> HTMLResponse:
    context = {"steps": STEPS, "chosen": set(user.profile.taste_answers or [])}
    return templates.TemplateResponse(request, "onboarding/index.html", context)


@router.post("/onboarding")
async def submit_onboarding(
    user: CurrentUser,
    session: Session,
    answers: Annotated[list[str] | None, Form()] = None,
) -> RedirectResponse:
    form = OnboardingForm(answers=answers or [])
    await save_answers(session, user, form.answers)
    return RedirectResponse("/catalog", status_code=status.HTTP_303_SEE_OTHER)


@router.post("/onboarding/skip")
async def skip_onboarding(user: CurrentUser, session: Session) -> RedirectResponse:
    await complete_onboarding(session, user)
    return RedirectResponse("/catalog", status_code=status.HTTP_303_SEE_OTHER)
