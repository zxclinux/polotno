import numpy as np
import pytest

from app.ml.embeddings import load_embeddings
from app.ml.exceptions import PopularityMismatchError
from app.ml.popularity import load_popularity, normalize_views


def test_normalize_views_all_equal_is_zero() -> None:
    np.testing.assert_allclose(normalize_views([0, 0]), [0, 0])


def test_prior_is_aligned_with_embeddings() -> None:
    popularity = load_popularity(load_embeddings().ids)

    np.testing.assert_array_equal(popularity.ids, load_embeddings().ids)
    assert popularity.prior.min() >= 0
    assert popularity.prior.max() == 1


def test_zscore_constant_is_zero() -> None:
    from app.ml.popularity import zscore

    np.testing.assert_allclose(zscore(np.array([0.3, 0.3, 0.3])), [0, 0, 0])


def test_blend_without_reactions_is_prior() -> None:
    from app.ml.popularity import blend

    prior = np.array([0.2, 0.9], dtype=np.float32)
    none = np.zeros(2)

    np.testing.assert_allclose(blend(prior, none, none), prior)


def test_blend_moves_with_likes() -> None:
    from app.ml.popularity import blend

    prior = np.array([0.2, 0.2], dtype=np.float32)

    moved = blend(prior, np.array([10, 0]), np.array([0, 10]))

    assert moved[0] > 0.2 > moved[1]


def test_popularity_must_match_embeddings() -> None:
    with pytest.raises(PopularityMismatchError):
        load_popularity(load_embeddings().ids[:-1])
