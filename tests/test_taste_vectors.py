import numpy as np
import pytest

from app.features.onboarding.options import OPTION_KEYS
from app.ml.taste import base_vector, load_taste_vectors
from scripts.build_taste_vectors import RATED_IMAGE_NUMBERS, RULES, matching_ids
from scripts.dataset import load_artists, load_artworks


def unit(*values: float) -> np.ndarray:
    vector = np.array(values, dtype=np.float32)
    return vector / np.linalg.norm(vector)


def test_vectors_cover_every_option_and_are_unit() -> None:
    vectors = load_taste_vectors()

    assert set(vectors) == OPTION_KEYS
    for vector in vectors.values():
        assert vector.shape == (512,)
        assert np.linalg.norm(vector) == pytest.approx(1, abs=1e-5)


def test_rules_exclude_rated_works() -> None:
    works = load_artworks(load_artists())
    rated = set(works[works["image_n"].isin(RATED_IMAGE_NUMBERS)]["id"])

    marine = matching_ids(works, RULES["directions:marine-landscape"])

    assert len(rated) == 12
    assert len(marine) > 100
    assert not rated & set(marine)


def test_base_vector_weighs_steps_equally() -> None:
    vectors = {
        "genres:a": unit(1, 0, 0),
        "genres:b": unit(0, 1, 0),
        "moods:c": unit(0, 0, 1),
    }

    result = base_vector(["genres:a", "genres:b", "moods:c"], vectors)

    genres = (vectors["genres:a"] + vectors["genres:b"]) / 2
    expected = (genres + vectors["moods:c"]) / 2
    assert result is not None
    np.testing.assert_allclose(result, expected / np.linalg.norm(expected), atol=1e-6)


def test_base_vector_skips_empty_and_unknown() -> None:
    vectors = {"genres:a": unit(1, 0)}

    assert base_vector([], vectors) is None
    assert base_vector(["evil"], vectors) is None
    np.testing.assert_allclose(base_vector(["evil", "genres:a"], vectors), unit(1, 0))
