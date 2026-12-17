"""CLIP vectors for the LAPIS pictures, centred like the catalog (needs the `ml` extra).

Writes data/raw/lapis/embeddings.npz (image_id, clip) and keeps in overlap.csv only the rows
whose LAPIS picture has the matched catalog work as its nearest catalog vector.
A few minutes on a GPU, ~20 on a CPU.

    uv sync --extra ml
    uv run python -m scripts.embed_lapis
"""

import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm
from transformers import CLIPModel, CLIPProcessor

from app.ml.embeddings import load_embeddings
from scripts.lapis import (
    EMBEDDINGS,
    IMAGES,
    LAPIS_DIR,
    OVERLAP,
    catalog_mean,
    center,
    verified_overlap,
)

MODEL = "openai/clip-vit-base-patch32"
BATCH = 64


def main() -> None:
    images = pd.concat(
        pd.read_csv(LAPIS_DIR / "giaa" / f"{split}.csv")
        for split in ("train", "validation", "test")
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained(MODEL).eval().to(device)
    processor = CLIPProcessor.from_pretrained(MODEL)
    ids, vectors, broken = [], [], 0
    rows = list(zip(images["image_id"], images["path"], strict=True))
    for start in tqdm(range(0, len(rows), BATCH)):
        batch_ids, pictures = [], []
        for image_id, path in rows[start : start + BATCH]:
            try:
                pictures.append(Image.open(IMAGES / path).convert("RGB"))
                batch_ids.append(int(image_id))
            except OSError:
                broken += 1
        if not pictures:
            continue
        with torch.no_grad():
            inputs = processor(images=pictures, return_tensors="pt").to(device)
            features = model.get_image_features(**inputs).pooler_output.cpu()
        ids += batch_ids
        vectors.append(features.numpy().astype(np.float32))
    clip = center(np.concatenate(vectors), catalog_mean())
    np.savez_compressed(EMBEDDINGS, image_id=np.array(ids, dtype=np.int64), clip=clip)
    overlap = pd.read_csv(OVERLAP)
    lapis = dict(zip(ids, clip, strict=True))
    catalog = load_embeddings()
    kept = verified_overlap(overlap, lapis, catalog)
    kept.to_csv(OVERLAP, index=False)
    rows_of = dict(zip(catalog.ids.tolist(), range(len(catalog.ids)), strict=True))
    cosines = [
        float(lapis[i] @ catalog.clip[rows_of[a]])
        for i, a in zip(overlap.lapis_image_id, overlap.artwork_id, strict=True)
        if i in lapis and a in rows_of
    ]
    print(f"{len(ids)} vectors ({broken} unreadable) -> {EMBEDDINGS}")
    print(f"overlap {len(overlap)} -> {len(kept)} kept; median cosine {np.median(cosines):.3f}")


if __name__ == "__main__":
    main()
