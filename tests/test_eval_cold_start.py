import pandas as pd
import pytest

from app.ml.embeddings import load_embeddings
from app.ml.popularity import load_popularity
from app.ml.taste import load_taste_vectors
from scripts.eval_cold_start import evaluate, ndcg_at_k


def test_ndcg_perfect_is_one() -> None:
    assert ndcg_at_k([5, 4, 3, 2, 1], 5) == pytest.approx(1)


def test_ndcg_reversed_is_lower() -> None:
    assert ndcg_at_k([1, 2, 3, 4, 5], 5) < ndcg_at_k([5, 1, 2, 3, 4], 5) < 1


def test_evaluate_returns_five_rows() -> None:
    responses = pd.read_csv("data/survey/responses.csv")

    embeddings = load_embeddings()
    table = evaluate(responses, load_taste_vectors(), embeddings, load_popularity(embeddings.ids))

    assert list(table.index) == [
        "Профіль з опитувальника",
        "Перегляди Вікіпедії",
        "Гібрид (профіль + Вікіпедія)",
        "Популярність з опитування (leave-one-out)",
        "Випадково (1000 перестановок)",
    ]
    assert list(table.columns) == ["Spearman", "NDCG@5"]
    assert table.notna().all().all()
