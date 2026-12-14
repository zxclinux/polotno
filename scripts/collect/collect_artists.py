import re

import pandas as pd
from bs4 import BeautifulSoup
from rapidfuzz import fuzz, process

import settings
from utils import fetch, normalize, run_sparql

ARTISTS_PAGE = "https://www.wikiart.org/en/artists-by-nation/ukrainian/text-list"
MENU_ITEMS = {"art movements", "schools and groups", "genres", "fields", "nationalities",
              "centuries", "art movement", "school", "genre", "field", "nation", "century"}
NOT_ARTISTS = {"byzantine-mosaics", "orthodox-icons"}

CITIZENS_QUERY = f"""SELECT DISTINCT ?artist ?artistLabel WHERE {{
  ?artist wdt:P106 wd:{settings.PAINTER} ; wdt:P27 wd:{settings.UKRAINE} .
  SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
}}"""

BORN_IN_UKRAINE_QUERY = f"""SELECT DISTINCT ?artist ?artistLabel WHERE {{
  ?artist wdt:P106 wd:{settings.PAINTER} ; wdt:P19 ?birthplace .
  ?birthplace wdt:P17 wd:{settings.UKRAINE} .
  SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
}}"""


def fetch_wikiart_artists():
    soup = BeautifulSoup(fetch(ARTISTS_PAGE).text, "lxml")
    links = soup.select("main li a[href^='/en/']") or soup.select("li a[href^='/en/']")
    artists = {}
    for link in links:
        name = link.get_text(strip=True)
        match = re.fullmatch(r"/en/([a-z0-9\-]+)", link.get("href", ""))
        if not match or not name:
            continue
        slug = match.group(1)
        if slug in artists or slug in NOT_ARTISTS or slug.startswith(("artists-by", "paintings-by")):
            continue
        if name.lower() in MENU_ITEMS:
            continue
        artists[slug] = name
    return artists


def fetch_painters(query):
    painters = {}
    for row in run_sparql(query):
        qid = row["artist"]["value"].rsplit("/", 1)[-1]
        name = normalize(row.get("artistLabel", {}).get("value", qid))
        if name:
            painters[name] = qid
    return painters


def match_painter(name, painters, threshold=90):
    if name in painters:
        return painters[name]
    hit = process.extractOne(name, list(painters), scorer=fuzz.token_sort_ratio)
    if hit and hit[1] >= threshold:
        return painters[hit[0]]
    return None


def search_wikidata(name, threshold=88):
    response = fetch("https://www.wikidata.org/w/api.php", params={
        "action": "wbsearchentities", "search": name, "language": "en",
        "format": "json", "type": "item", "limit": 5}).json()
    best_qid, best_score = None, 0
    for item in response.get("search", []):
        score = fuzz.token_sort_ratio(normalize(name), normalize(item.get("label", "")))
        if score > best_score:
            best_qid, best_score = item["id"], score
    return best_qid if best_score >= threshold else None


def run():
    wikiart_artists = fetch_wikiart_artists()
    print("Українських авторів на WikiArt:", len(wikiart_artists))

    citizens = fetch_painters(CITIZENS_QUERY)
    born_in_ukraine = fetch_painters(BORN_IN_UKRAINE_QUERY)
    print("Громадяни України:", len(citizens), "| народжені в Україні:", len(born_in_ukraine))

    rows = []
    for slug, name in wikiart_artists.items():
        key = normalize(name)
        if qid := match_painter(key, citizens):
            nationality = "citizen"
        elif qid := match_painter(key, born_in_ukraine):
            nationality = "born_in_ukraine"
        else:
            qid, nationality = search_wikidata(name), "wikiart_only"
        rows.append({"qid": qid, "name": name, "wikiart_slug": slug, "nationality": nationality})

    artists = pd.DataFrame(rows)
    artists.to_csv(settings.ARTISTS_CSV, index=False)
    print("Збережено", settings.ARTISTS_CSV, "| авторів:", len(artists),
          "| з QID:", artists.qid.notna().sum())
    print("Національність:", artists.nationality.value_counts().to_dict())


if __name__ == "__main__":
    run()
