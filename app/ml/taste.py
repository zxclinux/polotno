from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

BASE_WEIGHT = 0.6
TRUST_LIKES_AFTER = 5
DISLIKE_WEIGHT = 0.3

TASTE_VECTORS_PATH = Path(__file__).resolve().parents[1] / "data" / "taste_vectors.npz"

Vector = NDArray[np.float32]


def load_taste_vectors() -> dict[str, Vector]:
    with np.load(TASTE_VECTORS_PATH) as data:
        return dict(zip(data["keys"].tolist(), data["vectors"], strict=True))


def _normalized(vector: Vector) -> Vector | None:
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 1e-6 else None


def base_vector(answers: Sequence[str], vectors: Mapping[str, Vector]) -> Vector | None:
    by_step: dict[str, list[Vector]] = {}
    for key in answers:
        if key in vectors:
            by_step.setdefault(key.split(":")[0], []).append(vectors[key])
    if not by_step:
        return None
    steps = [np.mean(chosen, axis=0) for chosen in by_step.values()]
    return _normalized(np.mean(steps, axis=0).astype(np.float32))


def base_weight(likes: int) -> float:
    return BASE_WEIGHT * TRUST_LIKES_AFTER / (TRUST_LIKES_AFTER + likes)


def taste_vector(base: Vector | None, liked: Vector, disliked: Vector) -> Vector | None:
    if base is None and not len(liked):
        return None
    weight = base_weight(len(liked)) if base is not None else 0.0
    parts = []
    if base is not None:
        parts.append(weight * base)
    if len(liked):
        parts.append((1 - weight) * liked.mean(axis=0))
    if len(disliked):
        parts.append(-DISLIKE_WEIGHT * disliked.mean(axis=0))
    return _normalized(np.sum(parts, axis=0).astype(np.float32))


def mmr(
    scores: Vector,
    vectors: Vector,
    artists: Sequence[int],
    k: int,
    lam: float = 0.7,
    per_artist: int = 3,
) -> list[int]:
    chosen: list[int] = []
    per: dict[int, int] = {}
    closest = np.zeros(len(scores), dtype=np.float32)
    available = np.ones(len(scores), dtype=bool)
    while len(chosen) < k and available.any():
        value = np.where(available, lam * scores - (1 - lam) * closest, -np.inf)
        best = int(np.argmax(value))
        available[best] = False
        if per.get(artists[best], 0) >= per_artist:
            continue
        chosen.append(best)
        per[artists[best]] = per.get(artists[best], 0) + 1
        closest = np.maximum(closest, vectors @ vectors[best])
    return chosen
