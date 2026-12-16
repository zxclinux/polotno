"""Offline clusters for the clusters page: a t-SNE map and every algorithm/k configuration.

Writes app/data/clusters.npz (ids, xy, one label array per configuration) and
app/data/clusters_meta.json (cluster names and sizes), and prints the quality metrics
that go into docs/DATA.md. Nothing here runs in the app.

    uv run python -m scripts.build_clusters
"""

import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.cluster import HDBSCAN, AgglomerativeClustering, KMeans
from sklearn.manifold import TSNE
from sklearn.metrics import (
    adjusted_mutual_info_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture

from app.features.artworks.labels import genre_label, style_label, terms
from app.ml.embeddings import load_embeddings
from scripts.dataset import load_artists, load_artworks

DATA = Path(__file__).resolve().parents[1] / "app" / "data"
OUT_PATH = DATA / "clusters.npz"
META_PATH = DATA / "clusters_meta.json"
K_VALUES = range(2, 17)
PARTITIONS = ("kmeans", "agglomerative", "gmm")
CONFIG_KEYS = [f"{algo}-{k}" for algo in PARTITIONS for k in K_VALUES] + ["hdbscan"]
SEED = 0

Labels = NDArray[np.int64]


def by_size(labels: Sequence[int] | Labels) -> Labels:
    labels = np.asarray(labels, dtype=np.int64)
    sizes = Counter(int(label) for label in labels if label >= 0)
    order = {label: rank for rank, (label, _) in enumerate(sizes.most_common())}
    return np.array([order.get(int(label), -1) for label in labels], dtype=np.int64)


def _most_common(values: list[str | None]) -> str | None:
    present = [value for value in values if value]
    return Counter(present).most_common(1)[0][0] if present else None


def name_clusters(
    labels: Labels, styles: Sequence[str | None], genres: Sequence[str | None]
) -> list[str]:
    names: list[str] = []
    seen: Counter[str] = Counter()
    for cluster in range(int(labels.max()) + 1):
        members = np.flatnonzero(labels == cluster)
        style = _most_common([styles[i] for i in members])
        genre = _most_common([genres[i] for i in members])
        parts = [
            label for label in (style and style_label(style), genre and genre_label(genre)) if label
        ]
        name = " · ".join(parts) or "Без назви"
        seen[name] += 1
        names.append(name if seen[name] == 1 else f"{name} · {seen[name]}")
    return names


def cluster(algo: str, k: int, points: NDArray[np.float32]) -> Labels:
    if algo == "kmeans":
        raw = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit_predict(points)
    elif algo == "agglomerative":
        raw = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(points)
    elif algo == "gmm":
        raw = GaussianMixture(
            n_components=k, covariance_type="diag", random_state=SEED
        ).fit_predict(points)
    else:
        raw = HDBSCAN(min_cluster_size=25, min_samples=5).fit_predict(points)
    return by_size(raw)


def first_term(value: object) -> str | None:
    return terms(value)[0] if isinstance(value, str) and value else None


def metrics(
    points: NDArray[np.float32], labels: Labels, truth: dict[str, list[str | None]]
) -> dict[str, float]:
    kept = labels >= 0
    x, y = points[kept], labels[kept]
    row = {
        "clusters": float(y.max() + 1),
        "noise": float(1 - kept.mean()),
        "silhouette": float(silhouette_score(x, y, sample_size=4000, random_state=SEED)),
        "davies_bouldin": float(davies_bouldin_score(x, y)),
        "calinski_harabasz": float(calinski_harabasz_score(x, y)),
    }
    for name, values in truth.items():
        known = np.array([value is not None for value in values]) & kept
        row[f"ami_{name}"] = float(
            adjusted_mutual_info_score([values[i] for i in np.flatnonzero(known)], labels[known])
        )
        row[f"n_{name}"] = float(known.sum())
    return row


def build() -> None:
    embeddings = load_embeddings()
    points = embeddings.pca
    works = load_artworks(load_artists()).set_index("id").reindex(embeddings.ids)
    styles = [first_term(value) for value in works["style"]]
    genres = [first_term(value) for value in works["genre"]]

    xy = TSNE(n_components=2, random_state=SEED, init="pca").fit_transform(points)
    xy = (xy - xy.min(axis=0)) / (xy.max(axis=0) - xy.min(axis=0))

    arrays: dict[str, NDArray[np.int16]] = {}
    meta: dict[str, dict[str, object]] = {}
    rows: dict[str, dict[str, float]] = {}
    for key in CONFIG_KEYS:
        algo, _, k = key.partition("-")
        labels = cluster(algo, int(k or 0), points)
        names = name_clusters(labels, styles, genres)
        counts = np.bincount(labels[labels >= 0], minlength=len(names))
        arrays[key] = labels.astype(np.int16)
        meta[key] = {
            "clusters": [{"name": n, "count": int(c)} for n, c in zip(names, counts, strict=True)],
            "noise": int((labels < 0).sum()),
        }
        rows[key] = metrics(points, labels, {"style": styles, "genre": genres})
        print(key, flush=True)

    np.savez_compressed(OUT_PATH, ids=embeddings.ids, xy=xy.astype(np.float32), **arrays)
    META_PATH.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(pd.DataFrame(rows).T.round(3).to_string())


if __name__ == "__main__":
    build()
