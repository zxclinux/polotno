"""Export the trained Two-Tower to app/data/two_tower.npz so the app runs it with numpy only.

Applies the item tower to every catalog work and stores the person tower's weights. Rerun after
scripts.train_two_tower or scripts.build_embeddings (needs the `ml` extra).

    uv run python -m scripts.export_two_tower
"""

import numpy as np
import torch
from numpy.typing import NDArray

from app.ml.embeddings import load_embeddings
from app.ml.two_tower import TWO_TOWER_PATH
from scripts.train_two_tower import MODEL_PATH
from scripts.two_tower import TwoTower, load


def arrays(
    model: TwoTower, clip: NDArray[np.float32], ids: NDArray[np.int64]
) -> dict[str, NDArray[np.generic]]:
    with torch.no_grad():
        items = model.item(torch.from_numpy(clip)).numpy().astype(np.float32)
    first, second = model.people[0], model.people[2]
    return {
        "ids": ids,
        "items": items,
        "w1": first.weight.detach().numpy().T.copy(),
        "b1": first.bias.detach().numpy().copy(),
        "w2": second.weight.detach().numpy().T.copy(),
        "b2": second.bias.detach().numpy().copy(),
    }


def main() -> None:
    embeddings = load_embeddings()
    np.savez_compressed(TWO_TOWER_PATH, **arrays(load(MODEL_PATH), embeddings.clip, embeddings.ids))
    print(f"Saved {len(embeddings.ids)} item vectors to {TWO_TOWER_PATH}")


if __name__ == "__main__":
    main()
