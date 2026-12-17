"""Train the Two-Tower on LAPIS people outside the test split (needs the `ml` extra).

Saves data/raw/lapis/two_tower.pt. Run scripts.import_lapis and scripts.embed_lapis first.

    uv run python -m scripts.train_two_tower
"""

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


def main() -> None:
    image_ids, clip = load_lapis_embeddings()
    row_of = {int(i): row for row, i in enumerate(image_ids)}
    split = split_users(with_signal(load_ratings()), set(pd.read_csv(OVERLAP)["lapis_image_id"]))
    people, valid = people_of(split.train, row_of), people_of(split.valid, row_of)
    print(f"train people {len(people)}, validation people {len(valid)}")
    model = TwoTower()
    log = train(model, people, valid, clip)
    print("validation MSE by epoch:", [round(v, 4) for v in log.valid])
    print(f"best {min(log.valid):.4f} vs predicting zero {log.baseline:.4f}")
    save(model, MODEL_PATH)
    print(f"saved {MODEL_PATH}")


if __name__ == "__main__":
    main()
