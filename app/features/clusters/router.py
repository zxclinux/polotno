from typing import Annotated
from urllib.parse import urlencode

from fastapi import APIRouter, Depends, Query, Request, Response
from fastapi.responses import HTMLResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.db import get_session
from app.core.templates import templates
from app.features.artworks.router import image_url
from app.features.artworks.service import artworks_by_ids, like_counts, reactions_for
from app.features.auth.dependencies import OnboardedUser
from app.features.clusters.schemas import (
    DEFAULT_K,
    ClusterLabels,
    ClusterMap,
    ClusterQuery,
    LegendRow,
)
from app.features.clusters.service import HALL_SIZE, hall, hero_works, map_points, selected
from app.ml.clusters import K_MAX, K_MIN, config_key

router = APIRouter()

Session = Annotated[AsyncSession, Depends(get_session)]
Params = Annotated[ClusterQuery, Query()]

ALGORITHM_LABELS = {
    "kmeans": "K-Means",
    "hdbscan": "HDBSCAN",
    "agglomerative": "Agglomerative",
    "gmm": "GMM",
}


def clusters_link(path: str, **params: str | int | None) -> str:
    defaults = {"algo": "kmeans", "k": DEFAULT_K, "page": 1}
    kept = {
        key: value
        for key, value in params.items()
        if value is not None and defaults.get(key) != value
    }
    return path + (f"?{urlencode(kept)}" if kept else "")


async def _hall_page(
    request: Request, session: Session, user: OnboardedUser, query: ClusterQuery, cluster: int
) -> dict[str, object]:
    key = config_key(query.algo, query.k)
    ids = hall(request.app.state.clusters, request.app.state.embeddings, key, cluster)
    start = (query.page - 1) * HALL_SIZE
    works = await artworks_by_ids(session, ids[start : start + HALL_SIZE])
    more = (
        clusters_link("/clusters", algo=query.algo, k=query.k, cluster=cluster, page=query.page + 1)
        if len(ids) > start + HALL_SIZE
        else None
    )
    return {
        "works": works,
        "more": more,
        "reactions": await reactions_for(session, user.id, [work.id for work in works]),
        "likes": await like_counts(session, [work.id for work in works]),
    }


@router.get("/clusters", response_class=HTMLResponse)
async def clusters_page(
    request: Request, user: OnboardedUser, session: Session, query: Params
) -> HTMLResponse:
    clusters = request.app.state.clusters
    key = config_key(query.algo, query.k)
    cluster = selected(clusters, key, query.cluster)
    context: dict[str, object] = {
        "user": user,
        "active": "clusters",
        "query": query,
        "algorithms": ALGORITHM_LABELS,
        "k_range": (K_MIN, K_MAX),
        "legend": clusters.legend[key],
        "noise": clusters.noise[key],
        "total": len(clusters.ids),
        "hero": await hero_works(session, clusters, request.app.state.embeddings, key),
        "cluster": cluster,
        "link": clusters_link,
        "works": [],
        "more": None,
        "reactions": {},
        "likes": {},
    }
    if cluster is not None:
        context |= await _hall_page(request, session, user, query, cluster)
    return templates.TemplateResponse(request, "clusters/index.html", context)


@router.get("/clusters/works", response_class=HTMLResponse)
async def clusters_works(
    request: Request, user: OnboardedUser, session: Session, query: Params
) -> HTMLResponse:
    cluster = selected(request.app.state.clusters, config_key(query.algo, query.k), query.cluster)
    context: dict[str, object] = {"works": [], "more": None, "reactions": {}, "likes": {}}
    if cluster is not None:
        context = await _hall_page(request, session, user, query, cluster)
    return templates.TemplateResponse(request, "clusters/_works.html", context)


@router.get("/api/clusters/labels")
async def cluster_labels(request: Request, user: OnboardedUser, query: Params) -> ClusterLabels:
    clusters = request.app.state.clusters
    key = config_key(query.algo, query.k)
    return ClusterLabels(
        labels=clusters.labels[key].tolist(),
        legend=[LegendRow(name=info.name, count=info.count) for info in clusters.legend[key]],
        noise=clusters.noise[key],
    )


@router.get("/api/clusters/map")
async def cluster_map(
    request: Request, response: Response, user: OnboardedUser, session: Session
) -> ClusterMap:
    response.headers["Cache-Control"] = "private, max-age=3600"
    state = request.app.state
    cached: ClusterMap | None = state.cluster_map
    if cached is None:
        points = await map_points(session, state.clusters)
        xy = state.clusters.xy
        cached = ClusterMap(
            ids=[point.id for point in points],
            row=[point.row for point in points],
            x=[round(float(xy[point.row, 0]), 4) for point in points],
            y=[round(float(xy[point.row, 1]), 4) for point in points],
            title=[point.title for point in points],
            thumb=[
                image_url(point.image_n, "thumb") if point.image_n is not None else None
                for point in points
            ],
        )
        state.cluster_map = cached
    return cached
