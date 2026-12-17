"""Train the Two-Tower on LAPIS people outside the test split (needs the `ml` extra).

Saves data/raw/lapis/two_tower.pt. Run scripts.import_lapis and scripts.embed_lapis first.

    uv run python -m scripts.train_two_tower
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.lapis import (
    LAPIS_DIR,
    OVERLAP,
    load_lapis_embeddings,
    load_ratings,
    split_users,
    with_signal,
)
from scripts.two_tower import Person, TwoTower, save, train

MODEL_PATH = LAPIS_DIR / "two_tower.pt"


def seed_from_argv() -> int:
    """`--seed N` picks another split and initialisation (default 0)."""
    return int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 0


def model_path(seed: int) -> Path:
    return MODEL_PATH if seed == 0 else LAPIS_DIR / f"two_tower_seed{seed}.pt"


def people_of(ratings: pd.DataFrame, row_of: dict[int, int]) -> list[Person]:
    known = ratings[ratings["image_id"].isin(row_of)]
    return [
        Person(
            rows=group["image_id"].map(row_of).to_numpy(np.int64),
            z=group["z"].to_numpy(np.float32),
        )
        for _, group in known.groupby("participant_id")
        if len(group) >= 4
    ]


def main(seed: int) -> None:
    image_ids, clip = load_lapis_embeddings()
    row_of = {int(i): row for row, i in enumerate(image_ids)}
    ratings = with_signal(load_ratings())
    # The same filter as scripts.eval_recs, so both pick the same test people.
    ratings = ratings[ratings["image_id"].isin(row_of)]
    split = split_users(ratings, set(pd.read_csv(OVERLAP)["lapis_image_id"]), seed)
    people, valid = people_of(split.train, row_of), people_of(split.valid, row_of)
    print(f"train people {len(people)}, validation people {len(valid)}")
    model = TwoTower()
    log = train(model, people, valid, clip, seed=seed)
    print("validation MSE by epoch:", [round(v, 4) for v in log.valid])
    print(f"best {min(log.valid):.4f} vs predicting zero {log.baseline:.4f}")
    save(model, model_path(seed))
    print(f"saved {model_path(seed)}")


if __name__ == "__main__":
    main(seed_from_argv())
