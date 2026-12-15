from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

EMBEDDINGS_PATH = Path(__file__).resolve().parents[1] / "data" / "embeddings.npz"


@dataclass(frozen=True)
class Embeddings:
    """Row i of `clip` and `pca` belongs to artwork `ids[i]`."""

    ids: NDArray[np.int64]
    clip: NDArray[
        np.float32
    ]  # CLIP ViT-B/32 image vectors, centered on the catalog mean, L2-normalized, 512d
    pca: NDArray[np.float32]  # PCA-50 of `clip`, for clustering


def load_embeddings() -> Embeddings:
    with np.load(EMBEDDINGS_PATH) as data:
        return Embeddings(ids=data["ids"], clip=data["clip"], pca=data["pca"])
