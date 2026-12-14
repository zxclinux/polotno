"""Raw dataset → tables with ids. Shared by seed_artworks.py and build_embeddings.py.

Ids are row numbers (from 1) in artists.csv and artworks_clean.csv. The DB and
app/data/embeddings.npz both rely on this, so rebuild both whenever the CSVs change.
"""

from pathlib import Path

import pandas as pd

RAW = Path("data/raw/polotno_data")


UNTITLED = "Без назви"
UKWIKI = "https://uk.wikipedia.org/wiki/"


def load_artists() -> pd.DataFrame:
    """artists.csv order fixes the ids; facts and bios come from scripts.enrich_artists."""
    artists = pd.read_csv(RAW / "artists.csv")[["name", "wikiart_slug", "nationality"]]
    enriched = pd.read_csv(RAW / "artists_enriched.csv")
    artists = artists.merge(enriched, on="name", how="left", validate="one_to_one")
    artists.insert(0, "id", range(1, len(artists) + 1))
    titles = artists["ukwiki_title"].str.replace(" ", "_")
    return artists.assign(
        birth_year=artists["birth_year"].astype("Int64"),
        death_year=artists["death_year"].astype("Int64"),
        # Empty = no QID to check: nothing says it isn't a person.
        is_person=artists["is_person"].fillna(True).astype(bool),
        wikipedia_url=UKWIKI + titles,
    ).rename(
        columns={
            "birth_place_uk": "birth_place",
            "movements_uk": "movements",
            "bio_uk": "bio",
        }
    )


def load_artworks(artists: pd.DataFrame) -> pd.DataFrame:
    works = pd.read_csv(RAW / "artworks_clean.csv")
    works.insert(0, "id", range(1, len(works) + 1))
    works["artist_id"] = works["artist_name"].map(artists.set_index("name")["id"])
    works["image_n"] = works["image_path"].str.extract(r"(\d+)\.jpg$")[0].astype("Int64")
    works["year"] = works["year"].astype("Int64")
    # Wikidata rows without a label carry their QID as the title.
    works.loc[works["title"].str.fullmatch(r"Q\d+"), "title"] = UNTITLED
    return works
