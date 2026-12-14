import json
from itertools import pairwise
from pathlib import Path

LABELS_PATH = Path(__file__).resolve().parents[2] / "data" / "labels_uk.json"

with LABELS_PATH.open(encoding="utf-8") as file:
    _labels: dict[str, dict[str, str]] = json.load(file)
GENRE_LABELS = _labels["genre"]
STYLE_LABELS = _labels["style"]
ERA_LABELS = _labels["era"]

# Key → (first year included, first year excluded); None = unbounded.
ERAS: dict[str, tuple[int | None, int | None]] = {
    "xvii-xviii": (None, 1800),
    "xix": (1800, 1900),
    "xx-early": (1900, 1950),
    "xx-late": (1950, 2000),
    "xxi": (2000, None),
}

TERM_SEPARATOR = ", "


def terms(value: str) -> list[str]:
    """Genres and styles are stored as comma-joined terms: "abstract, landscape"."""
    return value.split(TERM_SEPARATOR)


def _label(value: str, labels: dict[str, str]) -> str:
    return TERM_SEPARATOR.join(labels.get(term, term) for term in terms(value))


def genre_label(value: str) -> str:
    return _label(value, GENRE_LABELS)


def style_label(value: str) -> str:
    return _label(value, STYLE_LABELS)


def era_of(year: int | None) -> str | None:
    if year is None:
        return None
    return next(
        key
        for key, (start, end) in ERAS.items()
        if (start is None or year >= start) and (end is None or year < end)
    )


def plural_uk(n: int, forms: tuple[str, str, str]) -> str:
    one, few, many = forms
    if n % 10 == 1 and n % 100 != 11:
        return one
    if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        return few
    return many


def page_links(current: int, total: int) -> list[int | None]:
    """Page numbers to show: first, last and current±1; None marks a gap ("…")."""
    shown = sorted({1, total, *range(max(current - 1, 1), min(current + 1, total) + 1)})
    links: list[int | None] = [shown[0]]
    for previous, page in pairwise(shown):
        if page - previous > 1:
            links.append(None)
        links.append(page)
    return links
