"""Popularity prior: yearly uk + en Wikipedia pageviews of each artist → app/data/popularity.npz.

Every artwork inherits its artist's log-scaled, 0-1 normalized views; artists without an article
get 0. Raw counts go to data/raw/polotno_data/artist_pageviews.csv.

    uv run python -m scripts.fetch_popularity
"""

import time
from datetime import date, timedelta
from urllib.parse import quote

import httpx
import numpy as np

from app.ml.embeddings import load_embeddings
from app.ml.popularity import POPULARITY_PATH, normalize_views
from scripts.collect.settings import CONTACT
from scripts.dataset import RAW, load_artists, load_artworks

HEADERS = {"User-Agent": f"PolotnoPopularityBot/1.0 (academic project; {CONTACT})"}
WIKIDATA_API = "https://www.wikidata.org/w/api.php"
PAGEVIEWS = "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article"
PROJECTS = ("uk", "en")
DELAY = 0.1
RETRIES = 4
BATCH = 50


def last_twelve_months(today: date) -> tuple[str, str]:
    this_month = date(today.year, today.month, 1)
    start = date(this_month.year - 1, this_month.month, 1)
    return start.strftime("%Y%m%d"), (this_month - timedelta(days=1)).strftime("%Y%m%d")


def get(
    client: httpx.Client, url: str, params: dict[str, str] | None = None
) -> httpx.Response | None:
    for attempt in range(RETRIES + 1):
        time.sleep(DELAY)
        try:
            response = client.get(url, params=params)
        except httpx.TransportError:
            time.sleep(5 * (attempt + 1))
            continue
        retryable = response.status_code == 429 or response.status_code >= 500
        if not retryable:
            return response
        time.sleep(float(response.headers.get("retry-after", 5 * (attempt + 1))))
    return None


def sitelinks(client: httpx.Client, qids: list[str]) -> dict[str, dict[str, str]]:
    titles: dict[str, dict[str, str]] = {}
    for start in range(0, len(qids), BATCH):
        params = {
            "action": "wbgetentities",
            "ids": "|".join(qids[start : start + BATCH]),
            "props": "sitelinks",
            "sitefilter": "|".join(f"{p}wiki" for p in PROJECTS),
            "format": "json",
        }
        response = get(client, WIKIDATA_API, params)
        entities = response.json().get("entities", {}) if response is not None else {}
        for qid, entity in entities.items():
            links = entity.get("sitelinks", {})
            titles[qid] = {p: links[f"{p}wiki"]["title"] for p in PROJECTS if f"{p}wiki" in links}
    return titles


def views(client: httpx.Client, project: str, title: str, period: tuple[str, str]) -> int | None:
    article = quote(title.replace(" ", "_"), safe="")
    url = (
        f"{PAGEVIEWS}/{project}.wikipedia/all-access/user/{article}/monthly/{period[0]}/{period[1]}"
    )
    response = get(client, url)
    if response is not None and response.status_code == 404:
        return 0
    if response is None or response.status_code != 200:
        return None
    return sum(int(item["views"]) for item in response.json()["items"])


def build() -> None:
    artists = load_artists()
    works = load_artworks(artists)
    period = last_twelve_months(date.today())
    qids = sorted(artists["wikidata_qid"].dropna().unique().tolist())
    with httpx.Client(headers=HEADERS, timeout=30) as client:
        titles = sitelinks(client, qids)
        fetched = {
            (qid, title): views(client, project, title, period)
            for qid, links in titles.items()
            for project, title in links.items()
        }
    counts: dict[str, int] = {}
    for (qid, _), count in fetched.items():
        counts[qid] = counts.get(qid, 0) + (count or 0)
    failed = [title for (_, title), count in fetched.items() if count is None]
    if failed:
        print(f"No pageviews for {len(failed)} articles (counted as 0): {failed}")
    artists["pageviews"] = artists["wikidata_qid"].map(counts).fillna(0).astype(int)
    artists[["id", "name", "wikidata_qid", "pageviews"]].to_csv(
        RAW / "artist_pageviews.csv", index=False
    )
    artists["prior"] = normalize_views(artists["pageviews"].tolist())

    embeddings = load_embeddings()
    artist_of = works.set_index("id")["artist_id"]
    prior_of = artists.set_index("id")["prior"]
    prior = np.array([prior_of[artist_of[i]] for i in embeddings.ids.tolist()], dtype=np.float32)
    np.savez_compressed(POPULARITY_PATH, ids=embeddings.ids, prior=prior)
    top = artists.sort_values("pageviews", ascending=False).head(5)
    print(f"Saved {len(prior)} priors ({period[0]}-{period[1]}); top: {top['name'].tolist()}")


if __name__ == "__main__":
    build()
