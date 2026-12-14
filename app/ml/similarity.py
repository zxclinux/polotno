import numpy as np

from app.ml.embeddings import Embeddings


def similar(embeddings: Embeddings, artwork_id: int, k: int) -> list[int]:
    """Ids of the k artworks closest by CLIP cosine, best first; [] if it has no embedding."""
    row = int(np.searchsorted(embeddings.ids, artwork_id))
    if row == len(embeddings.ids) or embeddings.ids[row] != artwork_id:
        return []
    scores = embeddings.clip @ embeddings.clip[row]
    scores[row] = -np.inf
    k = min(k, len(scores) - 1)
    top = np.argpartition(-scores, k - 1)[:k]
    return [int(i) for i in embeddings.ids[top[np.argsort(-scores[top])]]]
