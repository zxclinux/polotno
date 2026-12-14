import re

import pandas as pd

from app.features.artworks.labels import (
    ERA_LABELS,
    ERAS,
    GENRE_LABELS,
    STYLE_LABELS,
    era_of,
    genre_label,
    page_links,
    plural_uk,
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


def test_unknown_label_falls_back() -> None:
    assert genre_label("zzz") == "zzz"


def test_every_dataset_value_is_translated() -> None:
    works = pd.read_csv("data/raw/polotno_data/artworks_clean.csv")
    for column, labels in (("genre", GENRE_LABELS), ("style", STYLE_LABELS)):
        for value in works[column].dropna().unique():
            for term in terms(value):
                assert term in labels, term
                assert CYRILLIC.search(labels[term]), term


def test_combined_value_is_split_and_translated() -> None:
    assert terms("abstract, landscape") == ["abstract", "landscape"]
    assert genre_label("abstract, landscape") == "Абстракція, Пейзаж"


def test_plural_uk() -> None:
    forms = ("твір", "твори", "творів")
    cases = {1: "твір", 2: "твори", 5: "творів", 11: "творів", 21: "твір", 1234: "твори"}
    for n, word in cases.items():
        assert plural_uk(n, forms) == word


def test_page_links() -> None:
    assert page_links(5, 335) == [1, None, 4, 5, 6, None, 335]
    assert page_links(1, 3) == [1, 2, 3]
    assert page_links(1, 1) == [1]


def test_every_era_has_a_label() -> None:
    assert ERA_LABELS.keys() == ERAS.keys()
