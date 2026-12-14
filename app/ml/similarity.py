from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from app.ml.embeddings import Embeddings


def similar(embeddings: Embeddings, artwork_id: int, k: int) -> list[int]:
    row = int(np.searchsorted(embeddings.ids, artwork_id))
    if row == len(embeddings.ids) or embeddings.ids[row] != artwork_id:
        return []
    scores = embeddings.clip @ embeddings.clip[row]
    scores[row] = -np.inf
    k = min(k, len(scores) - 1)
    top = np.argpartition(-scores, k - 1)[:k]
    return [int(i) for i in embeddings.ids[top[np.argsort(-scores[top])]]]


def rows_of(embeddings: Embeddings, ids: Sequence[int]) -> NDArray[np.int64]:
    wanted = np.asarray(ids, dtype=np.int64)
    rows = np.searchsorted(embeddings.ids, wanted)
    found = rows < len(embeddings.ids)
    found[found] = embeddings.ids[rows[found]] == wanted[found]
    return rows[found]
