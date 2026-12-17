import re

import pandas as pd

from app.features.artworks.labels import (
    GENRE_LABELS,
    STYLE_LABELS,
    era_of,
    terms,
)

CYRILLIC = re.compile("[А-Яа-яІіЇїЄєҐґ]")


def test_era_boundaries() -> None:
    assert era_of(1799) == "xvii-xviii"
    assert era_of(1800) == "xix"
    assert era_of(1949) == "xx-early"
    assert era_of(1950) == "xx-late"
    assert era_of(1999) == "xx-late"
    assert era_of(2000) == "xxi"
    assert era_of(None) is None


def test_every_dataset_value_is_translated() -> None:
    works = pd.read_csv("data/raw/polotno_data/artworks_clean.csv")
    for column, labels in (("genre", GENRE_LABELS), ("style", STYLE_LABELS)):
        for value in works[column].dropna().unique():
            for term in terms(value):
                assert term in labels, term
                assert CYRILLIC.search(labels[term]), term
