from typing import Annotated, Literal
from urllib.parse import urlencode

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import HTMLResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.db import get_session
from app.core.templates import templates
from app.features.artworks.labels import (
    ERA_LABELS,
    genre_label,
    page_links,
    plural_uk,
    style_label,
)
from app.features.artworks.schemas import CatalogQuery
from app.features.artworks.service import catalog
from app.features.auth.dependencies import OnboardedUser

router = APIRouter()

Session = Annotated[AsyncSession, Depends(get_session)]


def image_url(n: int, size: Literal["thumb", "full"]) -> str:
    return f"{get_settings().storage_url}/artworks/{size}/{n}.webp"


def catalog_url(query: CatalogQuery, **changes: str | int | None) -> str:
    """Catalog link with `changes` applied; any filter change starts again from page 1."""
    params = query.model_dump() | {"page": 1} | changes
    defaults = CatalogQuery().model_dump()
    kept = {key: value for key, value in params.items() if value and value != defaults[key]}
    return "/catalog" + (f"?{urlencode(kept)}" if kept else "")


def thousands(n: int) -> str:
    return f"{n:,}".replace(",", "\N{NARROW NO-BREAK SPACE}")


templates.env.filters.update(image_url=image_url, thousands=thousands)
templates.env.globals.update(
    catalog_url=catalog_url,
    genre_label=genre_label,
    style_label=style_label,
    era_label=ERA_LABELS.__getitem__,
    page_links=page_links,
    plural_uk=plural_uk,
)


@router.get("/catalog", response_class=HTMLResponse)
async def catalog_page(
    request: Request,
    user: OnboardedUser,
    session: Session,
    query: Annotated[CatalogQuery, Query()],
) -> HTMLResponse:
    page = await catalog(session, query)
    context = {"user": user, "active": "catalog", "query": query, "page": page}
    return templates.TemplateResponse(request, "artworks/catalog.html", context)
