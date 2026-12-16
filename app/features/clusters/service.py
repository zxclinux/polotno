from dataclasses import dataclass

import numpy as np
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.features.artworks.models import Artwork
from app.features.artworks.service import artworks_by_ids
from app.ml.clusters import Clusters
from app.ml.embeddings import Embeddings

HALL_SIZE = 24
HERO_CLUSTERS = 8
HERO_CANDIDATES = 20


@dataclass(frozen=True)
class MapPoint:
    id: int
    row: int
    title: str
    image_n: int | None


def selected(clusters: Clusters, key: str, cluster: int | None) -> int | None:
    if cluster is None or not 0 <= cluster < len(clusters.legend[key]):
        return None
    return cluster


def hall(clusters: Clusters, embeddings: Embeddings, key: str, cluster: int) -> list[int]:
    members = np.flatnonzero(clusters.labels[key] == cluster)
    vectors = embeddings.pca[members]
    distance = np.linalg.norm(vectors - vectors.mean(axis=0), axis=1)
    return [int(i) for i in clusters.ids[members[np.argsort(distance, kind="stable")]]]


async def map_points(session: AsyncSession, clusters: Clusters) -> list[MapPoint]:
    rows = await session.execute(
        select(Artwork.id, Artwork.title, Artwork.image_n).where(
            Artwork.id.in_(clusters.ids.tolist())
        )
    )
    found = {artwork_id: (title, image_n) for artwork_id, title, image_n in rows.all()}
    return [
        MapPoint(artwork_id, row, *found[artwork_id])
        for row, artwork_id in enumerate(clusters.ids.tolist())
        if artwork_id in found
    ]


async def hero_works(
    session: AsyncSession, clusters: Clusters, embeddings: Embeddings, key: str
) -> list[tuple[int, Artwork]]:
    candidates = {
        cluster: hall(clusters, embeddings, key, cluster)[:HERO_CANDIDATES]
        for cluster in range(min(HERO_CLUSTERS, len(clusters.legend[key])))
    }
    works = await artworks_by_ids(session, [i for ids in candidates.values() for i in ids])
    with_image = {work.id: work for work in works if work.image_n is not None}
    picks = []
    for cluster, ids in candidates.items():
        work = next((with_image[i] for i in ids if i in with_image), None)
        if work is not None:
            picks.append((cluster, work))
    return picks
