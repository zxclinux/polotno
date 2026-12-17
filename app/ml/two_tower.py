from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from app.ml.exceptions import TwoTowerMismatchError

TWO_TOWER_PATH = Path(__file__).resolve().parents[1] / "data" / "two_tower.npz"

Vector = NDArray[np.float32]


@dataclass(frozen=True)
class TwoTower:
    """The Two-Tower trained offline on LAPIS (scripts/train_two_tower.py), as numpy.

    `items` is the item tower already applied to every catalog work (row i ↔ `ids[i]`); the person
    tower is two linear layers, weights transposed so that `x @ w1 + b1`."""

    ids: NDArray[np.int64]
    items: NDArray[np.float32]
    w1: NDArray[np.float32]
    b1: NDArray[np.float32]
    w2: NDArray[np.float32]
    b2: NDArray[np.float32]


def load_two_tower(catalog_ids: NDArray[np.int64]) -> TwoTower:
    with np.load(TWO_TOWER_PATH) as data:
        model = TwoTower(**{name: data[name] for name in ("ids", "items", "w1", "b1", "w2", "b2")})
    if not np.array_equal(model.ids, catalog_ids):
        raise TwoTowerMismatchError("rerun scripts.export_two_tower after build_embeddings")
    return model


def person_vector(model: TwoTower, rows: NDArray[np.int64], z: NDArray[np.float32]) -> Vector:
    """Mean of the reacted works' item vectors weighted by the reaction (+1 like, -1 dislike)."""
    pooled = (model.items[rows] * z[:, None]).sum(axis=0) / max(len(rows), 1)
    hidden = np.maximum(pooled @ model.w1 + model.b1, 0)
    result: Vector = (hidden @ model.w2 + model.b2).astype(np.float32)
    return result


def scores(model: TwoTower, person: Vector) -> Vector:
    result: Vector = model.items @ person
    return result
