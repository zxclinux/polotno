import numpy as np

from app.ml.embeddings import Embeddings
from app.ml.similarity import similar


def embeddings(vectors: dict[int, list[float]]) -> Embeddings:
    clip = np.array(list(vectors.values()), dtype=np.float32)
    clip /= np.linalg.norm(clip, axis=1, keepdims=True)
    ids = np.array(list(vectors), dtype=np.int64)
    return Embeddings(ids=ids, clip=clip, pca=clip)


def test_similar_excludes_self_and_is_sorted() -> None:
    space = embeddings({10: [1, 0], 20: [0.9, 0.1], 30: [0, 1], 40: [0.7, 0.7]})

    assert similar(space, 10, 2) == [20, 40]


def test_similar_without_embedding_is_empty() -> None:
    space = embeddings({10: [1, 0], 20: [0, 1]})

    assert similar(space, 15, 3) == []


def test_similar_caps_k_at_available() -> None:
    space = embeddings({10: [1, 0], 20: [0, 1]})

    assert similar(space, 10, 8) == [20]
