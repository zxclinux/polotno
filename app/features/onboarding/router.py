from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse

from app.core.templates import templates
from app.features.auth.dependencies import CurrentUser

router = APIRouter()


@router.get("/onboarding", response_class=HTMLResponse)
async def onboarding(request: Request, user: CurrentUser) -> HTMLResponse:
    return templates.TemplateResponse(request, "onboarding/index.html", {"user": user})
