from typing import Annotated

from fastapi import APIRouter, Depends, Request, status
from fastapi.responses import HTMLResponse, RedirectResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.db import get_session
from app.core.templates import templates
from app.features.auth.dependencies import CurrentUser
from app.features.auth.service import complete_onboarding

router = APIRouter()


@router.get("/onboarding", response_class=HTMLResponse)
async def onboarding(request: Request, _: CurrentUser) -> HTMLResponse:
    return templates.TemplateResponse(request, "onboarding/index.html")


@router.post("/onboarding/skip")
async def skip_onboarding(
    user: CurrentUser, session: Annotated[AsyncSession, Depends(get_session)]
) -> RedirectResponse:
    await complete_onboarding(session, user.id)
    return RedirectResponse("/catalog", status_code=status.HTTP_303_SEE_OTHER)
