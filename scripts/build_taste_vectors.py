"""Onboarding option → 512d vector in the CLIP image space, saved to app/data/taste_vectors.npz.

Directions, genres and eras: centroid of the artworks matching a metadata rule.
Moods: CLIP text prompt → the 150 closest paintings → their centroid.
The 12 works rated in the survey take no part, so the cold-start evaluation stays honest.

    uv sync --extra ml
    uv run python -m scripts.build_taste_vectors
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray
from transformers import CLIPModel, CLIPProcessor

from app.features.onboarding.options import OPTION_KEYS
from app.ml.embeddings import load_embeddings
from app.ml.taste import TASTE_VECTORS_PATH
from scripts.dataset import load_artists, load_artworks

RATED_IMAGE_NUMBERS = [13, 78, 192, 393, 1402, 2010, 2617, 2923, 4284, 6797, 8062, 10646]
MODEL = "openai/clip-vit-base-patch32"
MOOD_NEIGHBOURS = 150


@dataclass(frozen=True)
class Rule:
    styles: frozenset[str] = field(default_factory=frozenset)
    genres: frozenset[str] = field(default_factory=frozenset)
    years: tuple[int | None, int | None] | None = None


def styles(*names: str) -> Rule:
    return Rule(styles=frozenset(names))


def genres(*names: str) -> Rule:
    return Rule(genres=frozenset(names))


def years(start: int | None, end: int | None) -> Rule:
    return Rule(years=(start, end))


RULES: dict[str, Rule] = {
    "directions:realism": styles("Realism"),
    "directions:classicism-portrait": styles("Neoclassicism", "Academicism", "Rococo", "Baroque"),
    "directions:marine-landscape": genres("marina", "landscape"),
    "directions:sacred-icons": genres("religious painting", "icon"),
    "directions:avant-garde": styles(
        "Cubism", "Cubo-Futurism", "Futurism", "Suprematism", "Constructivism", "Orphism"
    ),
    "directions:naive-folk": styles("Naïve Art (Primitivism)"),
    "directions:socialist-realism": styles("Socialist Realism"),
    "directions:contemporary": styles(
        "Contemporary",
        "Transavantgarde",
        "Neo-Pop Art",
        "Neo-Expressionism",
        "Conceptual Art",
        "Digital Art",
    ),
    "genres:landscape": genres("landscape", "cityscape"),
    "genres:portrait": genres("portrait", "self-portrait"),
    "genres:religious": genres("religious painting", "icon"),
    "genres:marine": genres("marina"),
    "genres:abstraction": Rule(genres=frozenset({"abstract"}), styles=frozenset({"Abstract Art"})),
    "genres:everyday": genres("genre painting"),
    "genres:still-life": genres("still life", "flower painting"),
    "eras:ancient-sacred": years(None, 1800),
    "eras:xix": years(1800, 1900),
    "eras:avant-garde-1910-30": years(1910, 1940),
    "eras:soviet": years(1940, 1991),
    "eras:contemporary": years(1991, None),
}

MOOD_PROMPTS = {
    "moods:dark": "a dark, moody painting with deep shadows",
    "moods:light": "a light, airy painting with pale bright colors",
    "moods:saturated": "a painting with vivid, saturated colors",
    "moods:muted": "a painting in muted, subdued colors",
    "moods:calm": "a calm, peaceful, quiet painting",
    "moods:expressive": "an expressive painting with energetic, dramatic brushstrokes",
    "moods:abstract": "an abstract painting of shapes and colors",
    "moods:figurative": "a figurative painting of people",
}


def _has_term(column: pd.Series, terms: frozenset[str]) -> pd.Series:
    return column.fillna("").str.split(", ").apply(lambda found: bool(terms & set(found)))


def matching_ids(works: pd.DataFrame, rule: Rule) -> list[int]:
    """Ids of artworks with an image that match `rule`, never the survey's rated works."""
    usable = works[works["image_n"].notna() & ~works["image_n"].isin(RATED_IMAGE_NUMBERS)]
    match = _has_term(usable["style"], rule.styles) | _has_term(usable["genre"], rule.genres)
    if rule.years is not None:
        start, end = rule.years
        year = usable["year"]
        in_range = year.notna()
        if start is not None:
            in_range &= year >= start
        if end is not None:
            in_range &= year < end
        match |= in_range.fillna(False).astype(bool)
    return usable[match]["id"].astype(int).tolist()


def _centroid(vectors: NDArray[np.float32]) -> NDArray[np.float32]:
    mean = vectors.mean(axis=0)
    return (mean / np.linalg.norm(mean)).astype(np.float32)


def build() -> None:
    works = load_artworks(load_artists())
    embeddings = load_embeddings()
    row = {int(i): r for r, i in enumerate(embeddings.ids)}
    excluded = set(works[works["image_n"].isin(RATED_IMAGE_NUMBERS)]["id"])
    usable_rows = np.array([r for i, r in row.items() if i not in excluded])

    vectors: dict[str, NDArray[np.float32]] = {}
    for key, rule in RULES.items():
        vectors[key] = _centroid(embeddings.clip[[row[i] for i in matching_ids(works, rule)]])

    model = CLIPModel.from_pretrained(MODEL)
    processor = CLIPProcessor.from_pretrained(MODEL)
    with torch.no_grad():
        inputs = processor(text=list(MOOD_PROMPTS.values()), return_tensors="pt", padding=True)
        text = model.get_text_features(**inputs).pooler_output.numpy()
    text /= np.linalg.norm(text, axis=1, keepdims=True)
    for key, prompt_vector in zip(MOOD_PROMPTS, text, strict=True):
        scores = embeddings.clip[usable_rows] @ prompt_vector
        nearest = usable_rows[np.argsort(-scores)[:MOOD_NEIGHBOURS]]
        vectors[key] = _centroid(embeddings.clip[nearest])

    assert set(vectors) == OPTION_KEYS
    keys = sorted(vectors)
    np.savez_compressed(
        TASTE_VECTORS_PATH, keys=np.array(keys), vectors=np.stack([vectors[k] for k in keys])
    )
    print(f"Saved {len(keys)} option vectors to {TASTE_VECTORS_PATH}")


if __name__ == "__main__":
    build()
