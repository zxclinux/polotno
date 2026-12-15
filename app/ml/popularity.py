from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from app.ml.exceptions import PopularityMismatchError

PRIOR_STRENGTH = 10

POPULARITY_PATH = Path(__file__).resolve().parents[1] / "data" / "popularity.npz"


@dataclass(frozen=True)
class Popularity:
    ids: NDArray[np.int64]
    prior: NDArray[np.float32]


def load_popularity(catalog_ids: NDArray[np.int64]) -> Popularity:
    with np.load(POPULARITY_PATH) as data:
        popularity = Popularity(ids=data["ids"], prior=data["prior"])
    if not np.array_equal(popularity.ids, catalog_ids):
        raise PopularityMismatchError("rerun scripts.fetch_popularity after build_embeddings")
    return popularity


def normalize_views(views: Sequence[float]) -> NDArray[np.float32]:
    logged: NDArray[np.float64] = np.log1p(np.asarray(views, dtype=np.float64))
    low, high = float(logged.min()), float(logged.max())
    if high == low:
        return np.zeros(len(logged), dtype=np.float32)
    scaled: NDArray[np.float64] = (logged - low) / (high - low)
    return scaled.astype(np.float32)


def blend(
    prior: NDArray[np.float32], likes: NDArray[np.int64], dislikes: NDArray[np.int64]
) -> NDArray[np.float32]:
    blended: NDArray[np.float64] = (likes - dislikes + PRIOR_STRENGTH * prior) / (
        likes + dislikes + PRIOR_STRENGTH
    )
    return blended.astype(np.float32)


def zscore(values: NDArray[np.float32]) -> NDArray[np.float32]:
    spread = float(values.std())
    if spread == 0:
        return np.zeros(len(values), dtype=np.float32)
    centered: NDArray[np.float32] = (values - values.mean()) / spread
    return centered.astype(np.float32)
