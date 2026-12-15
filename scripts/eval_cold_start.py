"""Cold-start check (hypothesis Г4): does the onboarding profile rank the 12 survey works the
way each respondent rated them? Compared with popularity and random order.

    uv run python -m scripts.eval_cold_start
"""

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from app.ml.embeddings import Embeddings, load_embeddings
from app.ml.similarity import rows_of
from app.ml.taste import Vector, base_vector, load_taste_vectors

K = 5
PERMUTATIONS = 1000


def ndcg_at_k(ratings_in_ranked_order: Sequence[float], k: int) -> float:
    gains = np.asarray(ratings_in_ranked_order, dtype=float)
    discounts = 1 / np.log2(np.arange(2, k + 2))
    ideal = np.sort(gains)[::-1][:k] @ discounts[: min(k, len(gains))]
    return float(gains[:k] @ discounts[: min(k, len(gains))] / ideal)


def _metrics(scores: np.ndarray, ratings: np.ndarray) -> tuple[float, float]:
    spearman = pd.Series(scores).corr(pd.Series(ratings), method="spearman")
    return float(spearman), ndcg_at_k(ratings[np.argsort(-scores, kind="stable")], K)


def evaluate(
    responses: pd.DataFrame, vectors: Mapping[str, Vector], embeddings: Embeddings
) -> pd.DataFrame:
    rating_columns = [c for c in responses.columns if c.startswith("rating_")]
    artwork_ids = [int(c.removeprefix("rating_")) for c in rating_columns]
    works = embeddings.clip[rows_of(embeddings, artwork_ids)]
    ratings = responses[rating_columns].to_numpy(dtype=float)
    rng = np.random.default_rng(0)

    rows: dict[str, list[tuple[float, float]]] = {"profile": [], "popular": [], "random": []}
    for i, answers in enumerate(responses["answers"].fillna("")):
        own = ratings[i]
        base = base_vector(answers.split(";"), vectors)
        if base is not None:
            rows["profile"].append(_metrics(works @ base, own))
        others = np.delete(ratings, i, axis=0).mean(axis=0)
        rows["popular"].append(_metrics(others, own))
        shuffled = [
            _metrics(rng.permutation(len(own)).astype(float), own) for _ in range(PERMUTATIONS)
        ]
        rows["random"].append(tuple(np.nanmean(shuffled, axis=0)))

    names = {
        "profile": "Профіль з опитувальника",
        "popular": "Популярність (leave-one-out)",
        "random": "Випадково (1000 перестановок)",
    }
    return pd.DataFrame(
        {names[key]: np.nanmean(values, axis=0) for key, values in rows.items()},
        index=["Spearman", "NDCG@5"],
    ).T.round(3)


if __name__ == "__main__":
    responses = pd.read_csv("data/survey/responses.csv")
    print(evaluate(responses, load_taste_vectors(), load_embeddings()).to_string())
