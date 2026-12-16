from collections.abc import Mapping
from typing import Literal, get_args

from pydantic import BaseModel, field_validator

from app.features.artworks.labels import ERAS
from app.features.artworks.models import ReactionValue

OrderKey = Literal["default", "new", "old", "title"]
SortKey = OrderKey | Literal["for_you"]


class CatalogQuery(BaseModel):
    q: str = ""
    genre: str | None = None
    style: str | None = None
    era: str | None = None
    sort: SortKey | None = None
    page: int = 1

    @field_validator("q", mode="before")
    @classmethod
    def strip_query(cls, value: object) -> str:
        return str(value).strip()

    @field_validator("genre", "style", mode="before")
    @classmethod
    def empty_to_none(cls, value: object) -> str | None:
        return str(value) if value else None

    @field_validator("era", mode="before")
    @classmethod
    def known_era(cls, value: object) -> str | None:
        return str(value) if value in ERAS else None

    @field_validator("sort", mode="before")
    @classmethod
    def known_sort(cls, value: object) -> str | None:
        known = (*get_args(OrderKey), "for_you")
        return str(value) if value in known else None

    @field_validator("page", mode="before")
    @classmethod
    def positive_page(cls, value: object) -> int:
        text = str(value)
        return max(int(text), 1) if text.isdigit() else 1


class ReactionIn(BaseModel):
    value: ReactionValue | None


class ReactionOut(BaseModel):
    value: ReactionValue | None
    likes: int


def resolve_order(
    requested: SortKey | None, scores: Mapping[int, float] | None
) -> tuple[SortKey, OrderKey | Mapping[int, float]]:
    if scores is not None and requested in (None, "for_you"):
        return "for_you", scores
    if requested is None or requested == "for_you":
        return "default", "default"
    return requested, requested
