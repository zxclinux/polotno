import pytest

from scripts.eval_cold_start import ndcg_at_k


def test_ndcg_perfect_is_one() -> None:
    assert ndcg_at_k([5, 4, 3, 2, 1], 5) == pytest.approx(1)


def test_ndcg_reversed_is_lower() -> None:
    assert ndcg_at_k([1, 2, 3, 4, 5], 5) < ndcg_at_k([5, 1, 2, 3, 4], 5) < 1
