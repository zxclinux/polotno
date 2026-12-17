import pytest

from scripts.rec_metrics import merge_rerank, ndcg_at_k, precision_at_k, recall_at_k, summarize


def test_ndcg_orders() -> None:
    assert ndcg_at_k([5, 4, 3, 2, 1], 5) == pytest.approx(1)
    assert ndcg_at_k([1, 2, 3, 4, 5], 5) < ndcg_at_k([5, 1, 2, 3, 4], 5) < 1


def test_precision_recall_and_people_without_likes() -> None:
    ranked = [True, False, True, False, False]

    assert precision_at_k(ranked, 2) == 0.5
    assert recall_at_k(ranked, 2) == 0.5
    assert recall_at_k([False, False], 2) is None
    assert summarize([{"r": 0.5}, {"r": None}, {"r": 1.0}]) == {"r": 0.75}


def test_agent_answer_never_loses_or_invents_candidates() -> None:
    assert merge_rerank([1, 2, 3, 4], [3, 99, 3, 1]) == [3, 1, 2, 4]
    assert merge_rerank([1, 2], []) == [1, 2]
