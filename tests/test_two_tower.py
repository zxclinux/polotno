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


def test_numpy_forward_matches_torch() -> None:
    torch = pytest.importorskip("torch")
    from app.ml.two_tower import TwoTower as Runtime
    from app.ml.two_tower import person_vector, scores
    from scripts.export_two_tower import arrays
    from scripts.two_tower import TwoTower

    rng = np.random.default_rng(1)
    clip = rng.normal(size=(30, 8)).astype(np.float32)
    model = TwoTower(dim_in=8, dim=4, hidden=16).eval()
    runtime = Runtime(**arrays(model, clip, np.arange(30, dtype=np.int64)))
    rows = np.array([1, 5, 7], dtype=np.int64)
    z = np.array([1.0, -1.0, 1.0], dtype=np.float32)

    with torch.no_grad():
        user = model.user(
            torch.from_numpy(clip[rows]).unsqueeze(0),
            torch.from_numpy(z).unsqueeze(0),
            torch.ones(1, 3),
        )
        expected = model.score(user, model.item(torch.from_numpy(clip)).unsqueeze(0))[0].numpy()

    np.testing.assert_allclose(
        scores(runtime, person_vector(runtime, rows, z)), expected, atol=1e-5
    )
