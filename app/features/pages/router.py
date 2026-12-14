from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse

from app.core.templates import templates
from app.features.auth.dependencies import OnboardedUser

router = APIRouter()


@router.get("/", response_class=HTMLResponse)
async def index(request: Request, user: OnboardedUser) -> HTMLResponse:
    return templates.TemplateResponse(request, "pages/index.html", {"user": user})
