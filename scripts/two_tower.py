"""Inductive Two-Tower: items from their CLIP vectors, people from the works they rated.

No per-person embeddings, so the model serves people it never saw (survey respondents, app
users) as long as they rated a few works. Needs the `ml` extra (torch).
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor, nn

MAX_SEEN = 64
BATCH = 32
PATIENCE = 4


@dataclass(frozen=True)
class Person:
    """Rows of the CLIP matrix this person rated, with their per-person standardized ratings."""

    rows: NDArray[np.int64]
    z: NDArray[np.float32]


@dataclass
class TrainLog:
    baseline: float
    valid: list[float] = field(default_factory=list)


def _mlp(dim_in: int, hidden: int, dim_out: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(dim_in, hidden), nn.ReLU(), nn.Linear(hidden, dim_out))


class TwoTower(nn.Module):
    def __init__(self, dim_in: int = 512, dim: int = 64, hidden: int = 256) -> None:
        super().__init__()
        self.config = {"dim_in": dim_in, "dim": dim, "hidden": hidden}
        self.items = _mlp(dim_in, hidden, dim)
        self.people = _mlp(dim, hidden, dim)

    def item(self, clip: Tensor) -> Tensor:
        return self.items(clip)

    def user(self, seen_clip: Tensor, seen_z: Tensor, mask: Tensor) -> Tensor:
        """Weighted mean of the seen works' item vectors (weight = standardized rating)."""
        weights = seen_z * mask
        pooled = (self.item(seen_clip) * weights.unsqueeze(-1)).sum(1)
        return self.people(pooled / mask.sum(1, keepdim=True).clamp(min=1))

    def score(self, user: Tensor, items: Tensor) -> Tensor:
        return (user.unsqueeze(1) * items).sum(-1)


def _pad(
    rows: Sequence[NDArray[np.int64]], values: Sequence[NDArray[np.float32]], clip: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    width = max(len(r) for r in rows)
    index = torch.zeros(len(rows), width, dtype=torch.long)
    z = torch.zeros(len(rows), width)
    mask = torch.zeros(len(rows), width)
    for i, (r, v) in enumerate(zip(rows, values, strict=True)):
        index[i, : len(r)] = torch.from_numpy(r)
        z[i, : len(r)] = torch.from_numpy(v)
        mask[i, : len(r)] = 1
    device = clip.device
    return clip[index.to(device)], z.to(device), mask.to(device)


Half = tuple[NDArray[np.int64], NDArray[np.float32], NDArray[np.int64], NDArray[np.float32]]


def _halves(person: Person, rng: np.random.Generator) -> Half:
    order = rng.permutation(len(person.rows))
    seen, target = order[: len(order) // 2][:MAX_SEEN], order[len(order) // 2 :][:MAX_SEEN]
    return person.rows[seen], person.z[seen], person.rows[target], person.z[target]


def _loss(
    model: TwoTower, batch: Sequence[Person], clip: Tensor, rng: np.random.Generator
) -> Tensor:
    parts = [_halves(p, rng) for p in batch]
    seen_clip, seen_z, seen_mask = _pad([p[0] for p in parts], [p[1] for p in parts], clip)
    target_clip, target_z, target_mask = _pad([p[2] for p in parts], [p[3] for p in parts], clip)
    predicted = model.score(model.user(seen_clip, seen_z, seen_mask), model.item(target_clip))
    return (((predicted - target_z) ** 2) * target_mask).sum() / target_mask.sum()


def train(
    model: TwoTower,
    people: Sequence[Person],
    valid: Sequence[Person],
    clip: NDArray[np.float32],
    epochs: int = 40,
    lr: float = 1e-3,
    seed: int = 0,
) -> TrainLog:
    """Each step hides half of every person's ratings and predicts them from the other half.
    Stops when validation loss hasn't improved for PATIENCE epochs; keeps the best weights."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    matrix = torch.from_numpy(clip).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    valid_rng = np.random.default_rng(seed + 1)
    valid_parts = [_halves(p, valid_rng) for p in valid]
    log = TrainLog(baseline=float(np.mean(np.concatenate([p[3] for p in valid_parts]) ** 2)))
    best, best_state, stale = np.inf, None, 0
    for _ in range(epochs):
        model.train()
        order = rng.permutation(len(people))
        for start in range(0, len(order), BATCH):
            optimizer.zero_grad()
            _loss(model, [people[i] for i in order[start : start + BATCH]], matrix, rng).backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            loss = float(_loss(model, valid, matrix, np.random.default_rng(seed + 1)))
        log.valid.append(loss)
        if loss < best:
            best, best_state, stale = loss, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            stale += 1
            if stale >= PATIENCE:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.cpu()
    return log


def save(model: TwoTower, path: Path) -> None:
    torch.save({"config": model.config, "state": model.state_dict()}, path)


def load(path: Path) -> TwoTower:
    saved = torch.load(path, weights_only=True)
    model = TwoTower(**saved["config"])
    model.load_state_dict(saved["state"])
    model.eval()
    return model
