from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

POPULARITY_PATH = Path(__file__).resolve().parents[1] / "data" / "popularity.npz"


@dataclass(frozen=True)
class Popularity:
    ids: NDArray[np.int64]
    prior: NDArray[np.float32]


def load_popularity() -> Popularity:
    with np.load(POPULARITY_PATH) as data:
        return Popularity(ids=data["ids"], prior=data["prior"])


def normalize_views(views: Sequence[float]) -> NDArray[np.float32]:
    logged: NDArray[np.float64] = np.log1p(np.asarray(views, dtype=np.float64))
    low, high = float(logged.min()), float(logged.max())
    if high == low:
        return np.zeros(len(logged), dtype=np.float32)
    scaled: NDArray[np.float64] = (logged - low) / (high - low)
    return scaled.astype(np.float32)
