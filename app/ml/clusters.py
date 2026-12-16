import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from app.ml.exceptions import ClustersMismatchError

DATA = Path(__file__).resolve().parents[1] / "data"
CLUSTERS_PATH = DATA / "clusters.npz"
META_PATH = DATA / "clusters_meta.json"
ALGORITHMS = ("kmeans", "hdbscan", "agglomerative", "gmm")
K_MIN, K_MAX = 2, 16


@dataclass(frozen=True)
class ClusterInfo:
    name: str
    count: int


@dataclass(frozen=True)
class Clusters:
    ids: NDArray[np.int64]
    xy: NDArray[np.float32]
    labels: dict[str, NDArray[np.int16]]
    legend: dict[str, list[ClusterInfo]]
    noise: dict[str, int]


def config_key(algo: str, k: int) -> str:
    return "hdbscan" if algo == "hdbscan" else f"{algo}-{k}"


def load_clusters(catalog_ids: NDArray[np.int64]) -> Clusters:
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    with np.load(CLUSTERS_PATH) as data:
        ids = data["ids"]
        if not np.array_equal(ids, catalog_ids):
            raise ClustersMismatchError("rerun scripts.build_clusters after build_embeddings")
        return Clusters(
            ids=ids,
            xy=data["xy"],
            labels={key: data[key] for key in meta},
            legend={
                key: [ClusterInfo(c["name"], c["count"]) for c in value["clusters"]]
                for key, value in meta.items()
            },
            noise={key: value["noise"] for key, value in meta.items()},
        )
