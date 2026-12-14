"""Survey → data/survey/responses.csv without names, emails, free text or timestamps.

Answers become onboarding option keys; the 12 ratings are keyed by artwork id.

    uv run python -m scripts.anonymize_survey
"""

from pathlib import Path

import pandas as pd

from app.features.onboarding.options import LABEL_TO_KEY, STEPS
from scripts.dataset import load_artists, load_artworks

RAW = Path("data/raw/survey/survey_responses.csv")
OUT = Path("data/survey/responses.csv")
RATED_IMAGE_NUMBERS = [13, 78, 192, 393, 1402, 2010, 2617, 2923, 4284, 6797, 8062, 10646]


def anonymize() -> pd.DataFrame:
    raw = pd.read_csv(RAW)
    columns = list(raw.columns)
    level = columns[2]
    step_columns = dict(zip((step.key for step in STEPS), columns[3:7], strict=True))
    rating_columns = columns[8:20]
    works = load_artworks(load_artists())
    artwork_of = works.dropna(subset=["image_n"]).set_index("image_n")["id"]

    def keys(row: pd.Series) -> str:
        found = [
            LABEL_TO_KEY[(step, label.strip())]
            for step, column in step_columns.items()
            if isinstance(row[column], str)
            for label in row[column].split(";")
        ]
        return ";".join(found)

    out = pd.DataFrame(
        {
            "respondent_id": range(1, len(raw) + 1),
            "level": raw[level],
            "answers": raw.apply(keys, axis=1),
        }
    )
    for column, n in zip(rating_columns, RATED_IMAGE_NUMBERS, strict=True):
        out[f"rating_{artwork_of[n]}"] = raw[column].astype(int)
    return out


if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    anonymize().to_csv(OUT, index=False)
    print(f"Saved {OUT}")
