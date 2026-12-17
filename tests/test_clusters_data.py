import json

import numpy as np
import pytest

from app.ml.clusters import load_clusters
from app.ml.embeddings import load_embeddings
from app.ml.exceptions import ClustersMismatchError
from scripts.build_clusters import CONFIG_KEYS, META_PATH, OUT_PATH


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


def test_clusters_must_match_embeddings() -> None:
    with pytest.raises(ClustersMismatchError):
        load_clusters(load_embeddings().ids[:-1])
