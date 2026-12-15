from datetime import date

import httpx
import numpy as np
import pytest

from app.ml.embeddings import load_embeddings
from app.ml.exceptions import PopularityMismatchError
from app.ml.popularity import load_popularity, normalize_views
from scripts.dataset import load_artists, load_artworks


def test_normalize_views_log_scales_to_unit_range() -> None:
    np.testing.assert_allclose(normalize_views([0, 9, 99]), [0, 0.5, 1], atol=1e-6)


def test_normalize_views_all_equal_is_zero() -> None:
    np.testing.assert_allclose(normalize_views([0, 0]), [0, 0])


def test_prior_is_aligned_with_embeddings() -> None:
    popularity = load_popularity(load_embeddings().ids)

    np.testing.assert_array_equal(popularity.ids, load_embeddings().ids)
    assert popularity.prior.min() >= 0
    assert popularity.prior.max() == 1


def test_famous_artist_is_above_median() -> None:
    popularity = load_popularity(load_embeddings().ids)
    works = load_artworks(load_artists())
    kuindzhi = works[works["artist_name"] == "Arkhyp Kuindzhi"]["id"]
    row = np.searchsorted(popularity.ids, int(kuindzhi.iloc[0]))

    assert popularity.prior[row] > np.median(popularity.prior)


def test_period_is_twelve_full_months() -> None:
    from scripts.fetch_popularity import last_twelve_months

    assert last_twelve_months(date(2026, 12, 15)) == ("20251201", "20261130")
    assert last_twelve_months(date(2026, 1, 3)) == ("20250101", "20251231")


def test_zscore_constant_is_zero() -> None:
    from app.ml.popularity import zscore

    np.testing.assert_allclose(zscore(np.array([0.3, 0.3, 0.3])), [0, 0, 0])


def test_blend_without_reactions_is_prior() -> None:
    from app.ml.popularity import blend

    prior = np.array([0.2, 0.9], dtype=np.float32)
    none = np.zeros(2)

    np.testing.assert_allclose(blend(prior, none, none), prior)


def test_blend_moves_with_likes() -> None:
    from app.ml.popularity import blend

    prior = np.array([0.2, 0.2], dtype=np.float32)

    moved = blend(prior, np.array([10, 0]), np.array([0, 10]))

    assert moved[0] > 0.2 > moved[1]


def test_popularity_must_match_embeddings() -> None:
    with pytest.raises(PopularityMismatchError):
        load_popularity(load_embeddings().ids[:-1])


def failing_client(handler: httpx.MockTransport) -> httpx.Client:
    return httpx.Client(transport=handler)


def test_views_failure_is_none(monkeypatch: pytest.MonkeyPatch) -> None:
    import scripts.fetch_popularity as fetch

    monkeypatch.setattr(fetch.time, "sleep", lambda _: None)
    bad = failing_client(httpx.MockTransport(lambda request: httpx.Response(400)))

    def broken(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("timeout")

    period = ("20251201", "20261130")
    assert fetch.views(bad, "uk", "Title", period) is None
    assert fetch.views(failing_client(httpx.MockTransport(broken)), "uk", "Title", period) is None


def test_sitelinks_skips_error_body(monkeypatch: pytest.MonkeyPatch) -> None:
    import scripts.fetch_popularity as fetch

    monkeypatch.setattr(fetch.time, "sleep", lambda _: None)
    body = {"error": {"code": "no-such-entity"}}
    client = failing_client(httpx.MockTransport(lambda request: httpx.Response(200, json=body)))

    assert fetch.sitelinks(client, ["Q1"]) == {}
