from datetime import UTC, datetime
from functools import partial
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
from app.features.artworks.schemas import (
    CatalogQuery,
    ReactionIn,
    ReactionOut,
    SortKey,
    resolve_order,
)
from app.features.artworks.service import (
    all_reactions,
    artwork_detail,
    artworks_by_ids,
    catalog,
    like_counts,
    liked_page,
    reactions_for,
    record_view,
    same_artist,
    set_reaction,
)
from app.features.auth.dependencies import CurrentUser, OnboardedUser
from app.features.recommend.service import (
    carousel,
    personal_scores,
    popularity_now,
    scores_for,
    taste_from,
    two_tower_scores,
)
from app.ml.similarity import similar

router = APIRouter()

Session = Annotated[AsyncSession, Depends(get_session)]

SIMILAR_COUNT = 8
COMMONS_FILE = "https://commons.wikimedia.org/wiki/Special:FilePath/"


def image_url(n: int, size: Literal["thumb", "full"]) -> str:
    return f"{get_settings().storage_url}/artworks/{size}/{n}.webp"


def catalog_link(query: CatalogQuery, default_sort: SortKey, **changes: str | int | None) -> str:
    params = query.model_dump() | {"page": 1} | changes
    defaults = CatalogQuery().model_dump() | {"sort": default_sort}
    kept = {key: value for key, value in params.items() if value and value != defaults[key]}
    return "/catalog" + (f"?{urlencode(kept)}" if kept else "")


def portrait_url(file: str) -> str:
    return f"{COMMONS_FILE}{file}?width=240"


def thousands(n: int) -> str:
    return f"{n:,}".replace(",", "\N{NARROW NO-BREAK SPACE}")


templates.env.filters.update(image_url=image_url, portrait_url=portrait_url, thousands=thousands)
templates.env.globals.update(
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
    embeddings = request.app.state.embeddings
    reactions = await all_reactions(session, user.id)
    state = request.app.state
    taste = taste_from(user, reactions, embeddings, state.taste_vectors)
    tower = two_tower_scores(state.two_tower, reactions)
    ranking = (
        personal_scores(embeddings, taste, await popularity_now(session, state.popularity), tower)
        if taste is not None or tower is not None
        else None
    )
    scores = scores_for(embeddings, ranking) if ranking is not None else None
    sort, order = resolve_order(query.sort, scores)
    seed = f"{user.id}:{datetime.now(UTC).date()}"
    page = await catalog(session, query, seed, order)
    unfiltered = not (query.q or query.genre or query.style or query.era)
    picks = (
        await carousel(session, embeddings, ranking, reactions.keys())
        if ranking is not None and page.page == 1 and unfiltered
        else []
    )
    default_sort: SortKey = "for_you" if scores is not None else "default"
    context = {
        "user": user,
        "active": "catalog",
        "query": query,
        "sort": sort,
        "has_taste": ranking is not None,
        "page": page,
        "picks": picks,
        "reactions": reactions,
        "likes": await like_counts(
            session, [work.id for work in page.items] + [pick.work.id for pick in picks]
        ),
        "catalog_url": partial(catalog_link, query, default_sort),
    }
    return templates.TemplateResponse(request, "artworks/catalog.html", context)


@router.get("/liked", response_class=HTMLResponse)
async def liked_works(
    request: Request,
    user: OnboardedUser,
    session: Session,
    page: Annotated[int, Query(ge=1, le=10_000)] = 1,
) -> HTMLResponse:
    liked = await liked_page(session, user.id, page)
    ids = [work.id for work in liked.items]
    context = {
        "user": user,
        "active": None,
        "page": liked,
        "reactions": {i: "like" for i in ids},
        "likes": await like_counts(session, ids),
        "catalog_url": lambda page: f"/liked?page={page}",
    }
    return templates.TemplateResponse(request, "artworks/liked.html", context)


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
        "likes": await like_counts(session, shown),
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
    likes = await like_counts(session, [artwork_id])
    return ReactionOut(value=value, likes=likes.get(artwork_id, 0))
