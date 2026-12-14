from datetime import UTC, datetime
from typing import Annotated, Literal
from urllib.parse import urlencode

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from fastapi.responses import HTMLResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.db import get_session
from app.core.templates import templates
from app.features.artworks.exceptions import ArtworkNotFoundError
from app.features.artworks.labels import (
    ERA_LABELS,
    era_of,
    genre_label,
    page_links,
    plural_uk,
    style_label,
    terms,
)
from app.features.artworks.schemas import CatalogQuery, ReactionIn, ReactionOut
from app.features.artworks.service import (
    artwork_detail,
    artworks_by_ids,
    catalog,
    reactions_for,
    record_view,
    same_artist,
    set_reaction,
)
from app.features.auth.dependencies import CurrentUser, OnboardedUser
from app.ml.similarity import similar

router = APIRouter()

Session = Annotated[AsyncSession, Depends(get_session)]

SIMILAR_COUNT = 8
COMMONS_FILE = "https://commons.wikimedia.org/wiki/Special:FilePath/"


def image_url(n: int, size: Literal["thumb", "full"]) -> str:
    return f"{get_settings().storage_url}/artworks/{size}/{n}.webp"


def catalog_url(query: CatalogQuery, **changes: str | int | None) -> str:
    """Catalog link with `changes` applied; any filter change starts again from page 1."""
    params = query.model_dump() | {"page": 1} | changes
    defaults = CatalogQuery().model_dump()
    kept = {key: value for key, value in params.items() if value and value != defaults[key]}
    return "/catalog" + (f"?{urlencode(kept)}" if kept else "")


def portrait_url(file: str) -> str:
    return f"{COMMONS_FILE}{file}?width=240"


def thousands(n: int) -> str:
    return f"{n:,}".replace(",", "\N{NARROW NO-BREAK SPACE}")


templates.env.filters.update(image_url=image_url, portrait_url=portrait_url, thousands=thousands)
templates.env.globals.update(
    catalog_url=catalog_url,
    genre_label=genre_label,
    style_label=style_label,
    era_label=ERA_LABELS.__getitem__,
    page_links=page_links,
    plural_uk=plural_uk,
    era_of=era_of,
    terms=terms,
)


@router.get("/catalog", response_class=HTMLResponse)
async def catalog_page(
    request: Request,
    user: OnboardedUser,
    session: Session,
    query: Annotated[CatalogQuery, Query()],
) -> HTMLResponse:
    # Per person and per day: own order, stable while paging, fresh tomorrow.
    seed = f"{user.id}:{datetime.now(UTC).date()}"
    page = await catalog(session, query, seed)
    reactions = await reactions_for(session, user.id, [work.id for work in page.items])
    context = {
        "user": user,
        "active": "catalog",
        "query": query,
        "page": page,
        "reactions": reactions,
    }
    return templates.TemplateResponse(request, "artworks/catalog.html", context)


@router.get("/artworks/{artwork_id:int}", response_class=HTMLResponse)
async def artwork_page(
    request: Request, artwork_id: int, user: OnboardedUser, session: Session
) -> HTMLResponse:
    try:
        work = await artwork_detail(session, artwork_id)
    except ArtworkNotFoundError as error:
        raise HTTPException(status.HTTP_404_NOT_FOUND) from error
    await record_view(session, user.id, work.id)
    similar_ids = similar(request.app.state.embeddings, work.id, SIMILAR_COUNT)
    similar_works = (
        await artworks_by_ids(session, similar_ids)
        if similar_ids
        else await same_artist(session, work, SIMILAR_COUNT)
    )
    shown = [work.id, *(item.id for item in similar_works)]
    context = {
        "user": user,
        "active": "catalog",
        "work": work,
        "similar": similar_works,
        "reactions": await reactions_for(session, user.id, shown),
    }
    return templates.TemplateResponse(request, "artworks/artwork.html", context)


@router.put("/api/artworks/{artwork_id:int}/reaction")
async def put_reaction(
    artwork_id: int, body: ReactionIn, user: CurrentUser, session: Session
) -> ReactionOut:
    try:
        value = await set_reaction(session, user.id, artwork_id, body.value)
    except ArtworkNotFoundError as error:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Твір не знайдено") from error
    return ReactionOut(value=value)
