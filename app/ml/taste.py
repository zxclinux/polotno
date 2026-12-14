from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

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
