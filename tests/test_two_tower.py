import numpy as np
import pytest


def test_training_learns_taste_directions() -> None:
    pytest.importorskip("torch")
    from scripts.two_tower import Person, TwoTower, train

    rng = np.random.default_rng(0)
    clip = rng.normal(size=(200, 8)).astype(np.float32)
    clip /= np.linalg.norm(clip, axis=1, keepdims=True)

    def person() -> Person:
        taste = rng.normal(size=8)
        rows = rng.choice(len(clip), size=60, replace=False)
        z = (clip[rows] @ taste).astype(np.float32)
        return Person(rows=rows, z=(z - z.mean()) / z.std())

    people, valid = [person() for _ in range(300)], [person() for _ in range(30)]

    log = train(TwoTower(dim_in=8, dim=8, hidden=32), people, valid, clip, epochs=60, lr=1e-2)

    assert min(log.valid) < 0.8 * log.baseline
