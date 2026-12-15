import numpy as np

from app.ml.taste import mmr, taste_vector

EMPTY = np.zeros((0, 2), dtype=np.float32)


def unit(*values: float) -> np.ndarray:
    vector = np.array(values, dtype=np.float32)
    return vector / np.linalg.norm(vector)


def rows(*vectors: np.ndarray) -> np.ndarray:
    return np.stack(vectors)


def test_taste_from_likes_only() -> None:
    result = taste_vector(None, rows(unit(1, 0)), EMPTY)

    np.testing.assert_allclose(result, unit(1, 0))


def test_taste_from_profile_only() -> None:
    np.testing.assert_allclose(taste_vector(unit(1, 1), EMPTY, EMPTY), unit(1, 1))


def test_dislikes_alone_give_no_taste() -> None:
    assert taste_vector(None, EMPTY, rows(unit(1, 0))) is None


def test_dislike_pushes_away() -> None:
    base = unit(1, 1)
    disliked = unit(0, 1)

    result = taste_vector(base, EMPTY, rows(disliked))

    assert result is not None
    assert float(result @ disliked) < float(base @ disliked)


def test_zero_vector_is_none() -> None:
    liked = np.array([[-1.5, 0.0]], dtype=np.float32)

    assert taste_vector(unit(1, 0), liked, EMPTY) is None


def test_mmr_caps_artist_and_prefers_diverse() -> None:
    near = unit(1, 0.01)
    scores = np.array([0.9, 0.89, 0.88, 0.87, 0.5], dtype=np.float32)
    vectors = rows(near, near, near, near, unit(0, 1))

    picked = mmr(scores, vectors, [1, 1, 1, 1, 2], k=4)

    assert 4 in picked
    assert sum(1 for i in picked if i < 4) <= 3


def test_profile_and_dislike_follow_spec_weights() -> None:
    base, disliked = unit(1, 0), unit(0, 1)

    result = taste_vector(base, EMPTY, rows(disliked))

    expected = 0.6 * base - 0.3 * disliked
    np.testing.assert_allclose(result, expected / np.linalg.norm(expected), atol=1e-6)


def test_base_weight_decays_with_likes() -> None:
    base, liked = unit(1, 0), unit(0, 1)

    one = taste_vector(base, rows(liked), EMPTY)
    five = taste_vector(base, rows(*[liked] * 5), EMPTY)

    np.testing.assert_allclose(one, unit(0.5, 0.5), atol=1e-6)
    np.testing.assert_allclose(five, unit(0.3, 0.7), atol=1e-6)
