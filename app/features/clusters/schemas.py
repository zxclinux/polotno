import re
from typing import Literal

from pydantic import BaseModel, field_validator

from app.ml.clusters import ALGORITHMS, K_MAX, K_MIN

Algorithm = Literal["kmeans", "hdbscan", "agglomerative", "gmm"]
DEFAULT_K = 8


def _integer(value: object) -> int | None:
    text = str(value).strip()
    return int(text) if re.fullmatch(r"-?[0-9]+", text) else None


class ClusterQuery(BaseModel):
    algo: Algorithm = "kmeans"
    k: int = DEFAULT_K
    cluster: int | None = None
    page: int = 1

    @field_validator("algo", mode="before")
    @classmethod
    def known_algo(cls, value: object) -> str:
        return str(value) if value in ALGORITHMS else "kmeans"

    @field_validator("k", mode="before")
    @classmethod
    def k_in_range(cls, value: object) -> int:
        k = _integer(value)
        return DEFAULT_K if k is None else min(max(k, K_MIN), K_MAX)

    @field_validator("cluster", mode="before")
    @classmethod
    def cluster_number(cls, value: object) -> int | None:
        return _integer(value)

    @field_validator("page", mode="before")
    @classmethod
    def positive_page(cls, value: object) -> int:
        return max(_integer(value) or 1, 1)


class LegendRow(BaseModel):
    name: str
    count: int


class ClusterLabels(BaseModel):
    labels: list[int]
    legend: list[LegendRow]
    noise: int


class ClusterMap(BaseModel):
    ids: list[int]
    row: list[int]
    x: list[float]
    y: list[float]
    title: list[str]
    thumb: list[str | None]
