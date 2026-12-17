"""Ranking metrics for offline evaluation; every list is in the order the model ranked items."""

from collections.abc import Mapping, Sequence

import numpy as np


def ndcg_at_k(gains_in_ranked_order: Sequence[float], k: int) -> float:
    gains = np.asarray(gains_in_ranked_order, dtype=float)
    discounts = 1 / np.log2(np.arange(2, k + 2))
    ideal = np.sort(gains)[::-1][:k] @ discounts[: min(k, len(gains))]
    return float(gains[:k] @ discounts[: min(k, len(gains))] / ideal)


def precision_at_k(liked_in_ranked_order: Sequence[bool], k: int) -> float:
    return float(np.mean(liked_in_ranked_order[:k]))


def recall_at_k(liked_in_ranked_order: Sequence[bool], k: int) -> float | None:
    total = sum(liked_in_ranked_order)
    return sum(liked_in_ranked_order[:k]) / total if total else None


def summarize(rows: Sequence[Mapping[str, float | None]]) -> dict[str, float]:
    """Mean of each metric over people, skipping people the metric is undefined for."""
    keys = dict.fromkeys(key for row in rows for key in row)
    return {
        key: float(np.mean([row[key] for row in rows if row.get(key) is not None])) for key in keys
    }
