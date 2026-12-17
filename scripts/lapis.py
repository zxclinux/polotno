"""LAPIS (Leuven Art Personalized Image Set): paths and helpers shared by the T8 scripts.

https://huggingface.co/datasets/asmaerten/LAPIS — CC BY-NC 4.0, Maerten et al., CVPRW 2025.
Raw files live in data/raw/lapis/ and never go into git.
"""

import re
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from app.ml.embeddings import Embeddings
from scripts.dataset import RAW, load_artists, load_artworks

LAPIS_DIR = Path("data/raw/lapis")
RATINGS = LAPIS_DIR / "piaa" / "piaa.csv"
IMAGES = LAPIS_DIR / "images"
OVERLAP = LAPIS_DIR / "overlap.csv"
EMBEDDINGS = LAPIS_DIR / "embeddings.npz"
WIKIART_IMAGE = re.compile(r"wikiart\.org/images/([^/]+)/([^/!.]+)")
TRAILING_YEAR = re.compile(r"-\d{4}$")
MIN_TARGETS = 5
TEST_SHARE = 0.2
VALID_SHARE = 0.1


def title_slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", str(text).lower()).strip("-")


def wikiart_key(image_url: str) -> tuple[str, str] | None:
    """(artist slug, title slug) of a WikiArt image URL; None for anything else."""
    found = WIKIART_IMAGE.search(image_url)
    return (found.group(1), found.group(2)) if found else None


def match_overlap(images: pd.DataFrame, works: pd.DataFrame, artists: pd.DataFrame) -> pd.DataFrame:
    """LAPIS images that are catalog works: by WikiArt URL, else by title within the artist."""
    slug_of = dict(zip(artists["name"], artists["wikiart_slug"], strict=True))
    by_url: dict[tuple[str, str], int] = {}
    by_title: dict[tuple[str, str], int] = {}
    for work_id, artist, title, url in zip(
        works["id"], works["artist_name"], works["title"], works["image_url"], strict=True
    ):
        key = wikiart_key(url) if isinstance(url, str) else None
        if key is not None:
            by_url.setdefault(key, work_id)
        by_title.setdefault((slug_of.get(artist, ""), title_slug(title)), work_id)
    rows = []
    for image_id, artist, title in zip(
        images["image_id"], images["artist"], images["title"], strict=True
    ):
        slug = title_slug(str(title).removesuffix(".jpg"))
        undated = TRAILING_YEAR.sub("", slug)
        work_id = (
            by_url.get((artist, slug))
            or by_title.get((artist, slug))
            or by_title.get((artist, undated))
        )
        if work_id is not None:
            rows.append((int(image_id), int(work_id)))
    matched = pd.DataFrame(rows, columns=["lapis_image_id", "artwork_id"])
    return matched.drop_duplicates("lapis_image_id")


def load_ratings() -> pd.DataFrame:
    ratings = pd.read_csv(RATINGS, keep_default_na=False, na_values=[""])
    return ratings[["participant_id", "image_id", "rating", "artist", "title", "style", "genre"]]


def with_signal(ratings: pd.DataFrame) -> pd.DataFrame:
    """Adds `z` (rating standardized per person; 0 if they gave one value) and `liked`
    (the person's top third)."""
    by_person = ratings.groupby("participant_id")["rating"]
    spread = by_person.transform("std").fillna(0)
    centered = ratings["rating"] - by_person.transform("mean")
    z = np.where(spread > 0, centered / spread.where(spread > 0, 1), 0.0)
    liked = ratings["rating"] >= by_person.transform(lambda r: r.quantile(2 / 3))
    return ratings.assign(z=z.astype(np.float32), liked=liked)


@dataclass(frozen=True)
class Split:
    train: pd.DataFrame
    valid: pd.DataFrame
    test_history: pd.DataFrame
    test_targets: pd.DataFrame


def split_users(ratings: pd.DataFrame, overlap_images: Collection[int], seed: int = 0) -> Split:
    """Test people: some with at least MIN_TARGETS ratings of catalog works. Nothing a test
    person rated reaches training; other people's ratings of catalog works do (as for the
    popularity baseline), so the model learns about the catalog itself."""
    in_overlap = ratings["image_id"].isin(set(overlap_images))
    targets_per_person = ratings[in_overlap].groupby("participant_id").size()
    eligible = np.sort(targets_per_person[targets_per_person >= MIN_TARGETS].index.to_numpy())
    rng = np.random.default_rng(seed)
    test = set(rng.choice(eligible, size=round(len(eligible) * TEST_SHARE), replace=False).tolist())
    rest = np.sort(np.array([p for p in ratings["participant_id"].unique() if p not in test]))
    valid = set(rng.choice(rest, size=round(len(rest) * VALID_SHARE), replace=False).tolist())
    person = ratings["participant_id"]
    outside = ratings[~in_overlap]
    return Split(
        train=ratings[~person.isin(test | valid)],
        valid=ratings[person.isin(valid)],
        test_history=outside[outside["participant_id"].isin(test)],
        test_targets=ratings[in_overlap & person.isin(test)],
    )


def center(raw: NDArray[np.float32], mean: NDArray[np.float32]) -> NDArray[np.float32]:
    """The catalog's rule (scripts/build_embeddings.py): L2, minus the catalog mean, L2."""
    unit = raw / np.linalg.norm(raw, axis=1, keepdims=True)
    centered = unit - mean
    result: NDArray[np.float32] = (
        centered / np.linalg.norm(centered, axis=1, keepdims=True)
    ).astype(np.float32)
    return result


def catalog_mean() -> NDArray[np.float32]:
    """Mean of the L2-normalized raw CLIP vectors of the catalog works build_embeddings keeps."""
    works = load_artworks(load_artists()).dropna(subset=["image_path"])
    with np.load(RAW / "clip_embeddings.npz") as raw:
        by_path = dict(zip(raw["paths"], raw["emb"], strict=True))
    clip = np.stack([by_path[path] for path in works["image_path"]]).astype(np.float32)
    mean: NDArray[np.float32] = (clip / np.linalg.norm(clip, axis=1, keepdims=True)).mean(axis=0)
    return mean


def verified_overlap(
    overlap: pd.DataFrame, lapis: Mapping[int, NDArray[np.float32]], catalog: Embeddings
) -> pd.DataFrame:
    """Rows whose LAPIS picture has the matched catalog work as its nearest catalog vector; if
    several pictures claim one work, the closest wins.

    Copies of one picture land at cosine 0.83-0.99 after centring, so a fixed threshold either
    drops true pairs or keeps a different painting with a similar title; the nearest neighbour
    separates them."""
    rows = dict(zip(catalog.ids.tolist(), range(len(catalog.ids)), strict=True))
    closeness = []
    for image_id, artwork_id in zip(overlap["lapis_image_id"], overlap["artwork_id"], strict=True):
        vector = lapis.get(image_id)
        nearest = int(catalog.ids[np.argmax(catalog.clip @ vector)]) if vector is not None else None
        same = nearest == artwork_id and vector is not None
        closeness.append(float(catalog.clip[rows[artwork_id]] @ vector) if same else np.nan)
    kept = overlap.assign(closeness=closeness).dropna(subset=["closeness"])
    # Two LAPIS pictures can both have one catalog work nearest; only the closer one is it.
    kept = kept.sort_values("closeness", ascending=False).drop_duplicates("artwork_id")
    return kept.drop(columns="closeness").sort_index()


def load_lapis_embeddings() -> tuple[NDArray[np.int64], NDArray[np.float32]]:
    with np.load(EMBEDDINGS) as data:
        return data["image_id"], data["clip"]
