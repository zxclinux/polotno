"""Turn the notebook's CLIP output into app/data/embeddings.npz.

Keeps one vector per artwork with an image, ordered by artwork id: L2-normalized,
centered on the catalog mean (CLIP vectors crowd one direction) and normalized again,
and adds PCA-50 for clustering. CLIP itself is not run here.

    uv run python -m scripts.build_embeddings
"""

import numpy as np
from sklearn.decomposition import PCA

from app.ml.embeddings import EMBEDDINGS_PATH
from scripts.dataset import RAW, load_artists, load_artworks


def build() -> None:
    works = load_artworks(load_artists()).dropna(subset=["image_path"])
    with np.load(RAW / "clip_embeddings.npz") as raw:
        by_path = dict(zip(raw["paths"], raw["emb"], strict=True))
    clip = np.stack([by_path[path] for path in works["image_path"]]).astype(np.float32)
    clip /= np.linalg.norm(clip, axis=1, keepdims=True)
    clip -= clip.mean(axis=0)
    clip /= np.linalg.norm(clip, axis=1, keepdims=True)
    pca = PCA(n_components=50, random_state=0).fit_transform(clip).astype(np.float32)
    np.savez_compressed(EMBEDDINGS_PATH, ids=works["id"].to_numpy(np.int64), clip=clip, pca=pca)
    print(f"Saved {len(works)} vectors to {EMBEDDINGS_PATH}")


if __name__ == "__main__":
    build()
