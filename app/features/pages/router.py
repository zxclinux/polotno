from fastapi import APIRouter, status
from fastapi.responses import RedirectResponse

router = APIRouter()


@router.get("/")
async def index() -> RedirectResponse:
    return RedirectResponse("/catalog", status_code=status.HTTP_303_SEE_OTHER)
