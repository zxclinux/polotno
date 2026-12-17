"""Alternatives to the Two-Tower for the offline comparison (no torch here).

- hybrid: Two-Tower and popularity, standardized and mixed with the app's popularity weight;
- ridge: a per-person linear model on CLIP fitted to that person's history;
- LightGBM LambdaMART on hand-made features (content, popularity, artist/style/genre history).
Fixed settings are chosen before looking at test people; none is tuned on them.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from app.features.recommend.service import POPULARITY_WEIGHT

RIDGE = 10.0
MAX_TARGETS = 64
LABEL_EDGES = (-1.0, -0.3, 0.3, 1.0)
FEATURES = (
    "content",
    "ridge",
    "item_popularity",
    "artist_popularity",
    "same_artist",
    "same_style",
    "same_genre",
)

Vector = NDArray[np.float64]


def standardized(values: Vector) -> Vector:
    spread = float(values.std())
    return (values - values.mean()) / spread if spread > 0 else np.zeros(len(values))


def hybrid(tower: Vector, popularity: Vector) -> Vector:
    return standardized(tower) + POPULARITY_WEIGHT * standardized(popularity)


def content(
    seen: NDArray[np.float32], liked: NDArray[np.bool_], items: NDArray[np.float32]
) -> Vector:
    if not liked.any():
        return np.zeros(len(items))
    taste = seen[liked].mean(axis=0)
    return (items @ (taste / np.linalg.norm(taste))).astype(np.float64)


def ridge(seen: NDArray[np.float32], z: NDArray[np.float32], items: NDArray[np.float32]) -> Vector:
    """Closed-form ridge regression of the person's z on CLIP, applied to the items."""
    x = seen.astype(np.float64)
    weights = np.linalg.solve(x.T @ x + RIDGE * np.eye(x.shape[1]), x.T @ z.astype(np.float64))
    return (items.astype(np.float64) @ weights).astype(np.float64)


@dataclass(frozen=True)
class Popularity:
    """Sum and count of z per image and per artist over the people allowed to inform a ranking."""

    item_sum: pd.Series
    item_count: pd.Series
    artist_sum: pd.Series
    artist_count: pd.Series

    @classmethod
    def of(cls, ratings: pd.DataFrame) -> "Popularity":
        by_item = ratings.groupby("image_id")["z"]
        by_artist = ratings.groupby("artist")["z"]
        return cls(by_item.sum(), by_item.count(), by_artist.sum(), by_artist.count())

    def mean(
        self, ids: pd.Series, artists: pd.Series, own_z: Vector | None
    ) -> tuple[Vector, Vector]:
        """Item and artist popularity; with `own_z`, the person's own ratings are left out."""
        own = own_z if own_z is not None else np.zeros(len(ids))
        has_own = 1.0 if own_z is not None else 0.0
        item_sum = ids.map(self.item_sum).fillna(0).to_numpy(float) - own
        item_count = ids.map(self.item_count).fillna(0).to_numpy(float) - has_own
        artist_sum = artists.map(self.artist_sum).fillna(0).to_numpy(float) - own
        artist_count = artists.map(self.artist_count).fillna(0).to_numpy(float) - has_own
        with np.errstate(invalid="ignore", divide="ignore"):
            items = np.where(item_count > 0, item_sum / item_count, 0.0)
            by_artist = np.where(artist_count > 0, artist_sum / artist_count, 0.0)
        return items, by_artist


def _history_mean(history: pd.DataFrame, column: str, values: pd.Series) -> Vector:
    means = history.groupby(column)["z"].mean()
    return values.map(means).fillna(0).to_numpy(float)


def features(
    history: pd.DataFrame,
    targets: pd.DataFrame,
    clip: NDArray[np.float32],
    row_of: dict[int, int],
    popularity: Popularity,
    own_targets: bool,
) -> NDArray[np.float64]:
    """One row per target; `history`/`targets` carry image_id, z, liked, artist, style, genre."""
    seen = clip[history["image_id"].map(row_of).to_numpy()]
    items = clip[targets["image_id"].map(row_of).to_numpy()]
    item_pop, artist_pop = popularity.mean(
        targets["image_id"],
        targets["artist"],
        targets["z"].to_numpy(float) if own_targets else None,
    )
    columns = [
        content(seen, history["liked"].to_numpy(bool), items),
        ridge(seen, history["z"].to_numpy(np.float32), items),
        item_pop,
        artist_pop,
        _history_mean(history, "artist", targets["artist"]),
        _history_mean(history, "style", targets["style"]),
        _history_mean(history, "genre", targets["genre"]),
    ]
    return np.column_stack(columns)


def labels(z: Vector) -> NDArray[np.int64]:
    return np.digitize(z, LABEL_EDGES).astype(np.int64)


def training_rows(
    ratings: pd.DataFrame,
    clip: NDArray[np.float32],
    row_of: dict[int, int],
    popularity: Popularity,
    seed: int,
) -> tuple[NDArray[np.float64], NDArray[np.int64], list[int]]:
    """Each person's ratings split in half: history half builds features for the target half."""
    rng = np.random.default_rng(seed)
    x, y, groups = [], [], []
    for _, person in ratings.groupby("participant_id"):
        if len(person) < 8:
            continue
        order = rng.permutation(len(person))
        history = person.iloc[order[: len(order) // 2]]
        targets = person.iloc[order[len(order) // 2 :][:MAX_TARGETS]]
        x.append(features(history, targets, clip, row_of, popularity, own_targets=True))
        y.append(labels(targets["z"].to_numpy(float)))
        groups.append(len(targets))
    return np.vstack(x), np.concatenate(y), groups


def fit_ranker(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    clip: NDArray[np.float32],
    row_of: dict[int, int],
    seed: int,
) -> lgb.Booster:
    popularity = Popularity.of(pd.concat([train, valid]))
    x, y, groups = training_rows(train, clip, row_of, popularity, seed)
    vx, vy, vgroups = training_rows(valid, clip, row_of, popularity, seed + 1)
    params = {
        "objective": "lambdarank",
        "metric": "ndcg",
        "ndcg_eval_at": [5],
        "learning_rate": 0.05,
        "num_leaves": 15,
        "min_data_in_leaf": 50,
        "seed": seed,
        "verbose": -1,
    }
    data = lgb.Dataset(x, y, group=groups, feature_name=list(FEATURES))
    check = lgb.Dataset(vx, vy, group=vgroups, reference=data)
    return lgb.train(
        params,
        data,
        num_boost_round=500,
        valid_sets=[check],
        callbacks=[lgb.early_stopping(30, verbose=False)],
    )


def importance(booster: lgb.Booster) -> Sequence[tuple[str, float]]:
    gains = booster.feature_importance(importance_type="gain")
    total = gains.sum() or 1.0
    return sorted(zip(FEATURES, gains / total, strict=True), key=lambda item: -item[1])
