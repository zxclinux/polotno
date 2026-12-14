"""Raw dataset → tables with ids. Shared by seed_artworks.py and build_embeddings.py.

Ids are row numbers (from 1) in artists.csv and artworks_clean.csv. The DB and
app/data/embeddings.npz both rely on this, so rebuild both whenever the CSVs change.
"""

from pathlib import Path

import pandas as pd

RAW = Path("data/raw/polotno_data")


def load_artists() -> pd.DataFrame:
    artists = pd.read_csv(RAW / "artists.csv")
    bios = pd.read_csv(RAW / "texts.csv", encoding="utf-8-sig")[["artist_name", "wiki_text"]]
    artists = artists.merge(bios, left_on="name", right_on="artist_name", how="left")
    artists.insert(0, "id", range(1, len(artists) + 1))
    return artists


def load_artworks(artists: pd.DataFrame) -> pd.DataFrame:
    works = pd.read_csv(RAW / "artworks_clean.csv")
    works.insert(0, "id", range(1, len(works) + 1))
    works["artist_id"] = works["artist_name"].map(artists.set_index("name")["id"])
    works["image_n"] = works["image_path"].str.extract(r"(\d+)\.jpg$")[0].astype("Int64")
    works["year"] = works["year"].astype("Int64")
    return works
