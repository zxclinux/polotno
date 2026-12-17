"""Download LAPIS into data/raw/lapis/ and map its images onto catalog artwork ids.

Writes data/raw/lapis/overlap.csv (lapis_image_id, artwork_id). Re-running skips files already
downloaded. About 0.8 GB.

    uv run python -m scripts.import_lapis
"""

import pandas as pd
from huggingface_hub import snapshot_download

from scripts.dataset import load_artists, load_artworks
from scripts.lapis import LAPIS_DIR, OVERLAP, match_overlap

REPO = "asmaerten/LAPIS"


def main() -> None:
    snapshot_download(
        REPO,
        repo_type="dataset",
        local_dir=LAPIS_DIR,
        allow_patterns=["piaa/*", "giaa/*", "images/*"],
    )
    images = pd.concat(
        pd.read_csv(LAPIS_DIR / "giaa" / f"{split}.csv")
        for split in ("train", "validation", "test")
    )
    artists = load_artists()
    overlap = match_overlap(images, load_artworks(artists), artists)
    overlap.to_csv(OVERLAP, index=False)
    print(f"{len(images)} LAPIS images, {len(overlap)} of them are catalog works -> {OVERLAP}")


if __name__ == "__main__":
    main()
