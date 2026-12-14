from urllib.parse import quote, urljoin

from bs4 import BeautifulSoup

import settings
from utils import fetch, normalize, parse_args, process_artists

UARTLIB_URL = "https://en.uartlib.org/ukrainian-artists/"
SKIPPED_LINKS = ("/category/", "/tag/", "/page/", "#", "mailto:")


def fetch_wikipedia_summary(qid, languages=("uk", "en")):
    entity = fetch("https://www.wikidata.org/w/api.php", params={
        "action": "wbgetentities", "ids": qid, "props": "sitelinks", "format": "json"}).json()
    sitelinks = entity["entities"].get(qid, {}).get("sitelinks", {})
    for lang in languages:
        link = sitelinks.get(f"{lang}wiki")
        if link:
            url = f"https://{lang}.wikipedia.org/api/rest_v1/page/summary/{quote(link['title'])}"
            return fetch(url).json().get("extract", "")
    return ""


def fetch_uartlib_index():
    soup = BeautifulSoup(fetch(UARTLIB_URL).text, "lxml")
    index = {}
    for link in soup.select("a[href]"):
        name = link.get_text(strip=True)
        url = urljoin(UARTLIB_URL, link["href"])
        if len(name.split()) < 2 or "uartlib.org" not in url:
            continue
        if any(part in url for part in SKIPPED_LINKS):
            continue
        index.setdefault(normalize(name), url)
    return index


def fetch_uartlib_bio(url):
    soup = BeautifulSoup(fetch(url).text, "lxml")
    paragraphs = (p.get_text(" ", strip=True) for p in soup.select(".entry-content p, article p"))
    return "\n".join(p for p in paragraphs if len(p) > 40)


def run(full=False, limit=None):
    uartlib = fetch_uartlib_index()
    print("Сторінок в індексі UArtLib:", len(uartlib))

    def collect(artist):
        bio_url = uartlib.get(normalize(artist["name"]))
        return [{
            "artist_qid": artist["qid"],
            "artist_name": artist["name"],
            "wiki_text": fetch_wikipedia_summary(artist["qid"]),
            "uartlib_text": fetch_uartlib_bio(bio_url) if bio_url else "",
        }]

    process_artists("qid", settings.TEXTS_CSV, collect, full, limit, "Тексти")


if __name__ == "__main__":
    args = parse_args()
    run(args.full, args.limit)
