import json

import numpy as np
import pytest

from app.ml.clusters import ClusterInfo, config_key, load_clusters
from app.ml.embeddings import load_embeddings
from app.ml.exceptions import ClustersMismatchError
from scripts.build_clusters import CONFIG_KEYS, META_PATH, OUT_PATH, by_size, name_clusters


def test_by_size_renumbers_largest_first() -> None:
    labels = np.array([2, 2, 2, 0, 1, 1, -1])

    np.testing.assert_array_equal(by_size(labels), [0, 0, 0, 2, 1, 1, -1])


def test_names_are_style_genre_and_unique() -> None:
    labels = np.array([0, 0, 1, 1])
    styles = ["Realism", "Realism", "Realism", None]
    genres = ["landscape", "landscape", "landscape", "portrait"]

    assert name_clusters(labels, styles, genres) == [
        "Реалізм · Пейзаж",
        "Реалізм · Пейзаж · 2",
    ]


def test_shipped_files_cover_every_config() -> None:
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    with np.load(OUT_PATH) as data:
        assert sorted(data.files) == sorted([*CONFIG_KEYS, "ids", "xy"])
        np.testing.assert_array_equal(data["ids"], load_embeddings().ids)
        assert data["xy"].min() >= 0 and data["xy"].max() <= 1
        for key in CONFIG_KEYS:
            labels = data[key]
            clusters = meta[key]["clusters"]
            assert labels.min() >= -1 and labels.max() == len(clusters) - 1
            assert sum(c["count"] for c in clusters) + meta[key]["noise"] == len(labels)
            assert meta[key]["noise"] == 0 or key == "hdbscan"
    assert len(CONFIG_KEYS) == 46


def test_config_key() -> None:
    assert config_key("gmm", 12) == "gmm-12"
    assert config_key("hdbscan", 5) == "hdbscan"


def test_clusters_must_match_embeddings() -> None:
    with pytest.raises(ClustersMismatchError):
        load_clusters(load_embeddings().ids[:-1])


def test_loaded_legend_matches_meta() -> None:
    clusters = load_clusters(load_embeddings().ids)

    assert len(clusters.legend["kmeans-8"]) == 8
    assert all(isinstance(info, ClusterInfo) for info in clusters.legend["kmeans-8"])
    assert clusters.noise["hdbscan"] > 0
