"""Add Ukrainian-language facts and biographies to artists.csv.

Facts come from Wikidata, the biography from the lead of the uk Wikipedia page (falling back
to the first paragraph already in texts.csv). Artists without a QID are looked up by search
and accepted only if the candidate is a human artist linked to Ukraine.

    uv run python -m scripts.enrich_artists
"""

import csv
import re
import time
from typing import Any

import httpx

from scripts.collect.settings import CONTACT
from scripts.dataset import RAW

OUT = RAW / "artists_enriched.csv"
WIKIDATA_API = "https://www.wikidata.org/w/api.php"
UKWIKI_API = "https://uk.wikipedia.org/w/api.php"
HEADERS = {"User-Agent": f"PolotnoEnrichBot/1.0 (academic project; {CONTACT})"}
DELAY = 0.5
RETRIES = 4
BATCH = 50

HUMAN = "Q5"
UKRAINE = "Q212"
# USSR, Russian Empire, Austria-Hungary, Ukrainian SSR: count only with a birthplace in Ukraine.
FORMER_STATES = {"Q15180", "Q34266", "Q28513", "Q133356"}
ARTIST_OCCUPATIONS = {
    "Q1028181",  # painter
    "Q483501",  # artist
    "Q1925963",  # graphic artist
    "Q1281618",  # sculptor
    "Q3391743",  # visual artist
    "Q11569986",  # printmaker
    "Q644687",  # illustrator
    "Q329439",  # engraver
    "Q15296811",  # draughtsperson
}
ARTIST_WORDS = ("художни", "живопис", "графік", "скульптор", "painter", "artist", "sculptor")

# Spellings in artists.csv that no search finds; the hint is still verified like any candidate.
SEARCH_HINTS = {"Georgyi Yakutovytch": "Якутович Георгій"}
NON_PERSONS = {
    "Babak-Matveev": "art duo; Wikidata has it as Q97186828 'творчий дует', not a human",
}

BIO_MIN = 600
BIO_MAX = 1500
STRESS_MARKS = re.compile(r"[\u0300\u0301]")
REFERENCES = re.compile(r"\[[^\]\n]{1,40}\]")
# Date templates leave a sort key glued to the date: "1814(18140309)", "1909)(19090112)".
DATE_SORT_KEYS = re.compile(r"(?<=[\d)])\(\d{4,8}\)")
SENTENCE_END = re.compile(r"[.!?…]\s+(?=[A-ZА-ЯІЇЄҐ«])")

Json = dict[str, Any]


def api(client: httpx.Client, url: str, params: dict[str, str]) -> Json:
    for attempt in range(RETRIES + 1):
        time.sleep(DELAY)
        response = client.get(url, params=params | {"format": "json", "formatversion": "2"})
        retryable = response.status_code == 429 or response.status_code >= 500
        if not retryable or attempt == RETRIES:
            break
        time.sleep(float(response.headers.get("retry-after", 5 * (attempt + 1))))
    response.raise_for_status()
    result: Json = response.json()
    return result


def fetch_entities(client: httpx.Client, ids: list[str], props: str) -> dict[str, Json]:
    entities: dict[str, Json] = {}
    unique = sorted(set(ids))
    for start in range(0, len(unique), BATCH):
        params = {
            "action": "wbgetentities",
            "ids": "|".join(unique[start : start + BATCH]),
            "props": props,
            "languages": "uk|en",
            "sitefilter": "ukwiki",
        }
        entities |= api(client, WIKIDATA_API, params)["entities"]
    return entities


def statements(entity: Json, prop: str) -> list[Json]:
    ranked = [s for s in entity.get("claims", {}).get(prop, []) if s["rank"] != "deprecated"]
    ranked.sort(key=lambda s: s["rank"] != "preferred")
    return [s["mainsnak"]["datavalue"]["value"] for s in ranked if "datavalue" in s["mainsnak"]]


def item_ids(entity: Json, prop: str) -> list[str]:
    return [value["id"] for value in statements(entity, prop)]


def text(entity: Json, field: str, lang: str = "uk") -> str:
    value: str = entity.get(field, {}).get(lang, {}).get("value", "")
    return value


def year(entity: Json, prop: str) -> int | None:
    for value in statements(entity, prop):
        if value["precision"] >= 9:
            moment: str = value["time"]
            return int(moment[: moment.index("-", 1)])
    return None


def is_artist(entity: Json) -> bool:
    descriptions = f"{text(entity, 'descriptions')} {text(entity, 'descriptions', 'en')}".lower()
    return bool(ARTIST_OCCUPATIONS & set(item_ids(entity, "P106"))) or any(
        word in descriptions for word in ARTIST_WORDS
    )


def linked_to_ukraine(entity: Json, places: dict[str, Json]) -> bool:
    citizenship = set(item_ids(entity, "P27"))
    born_in_ukraine = any(
        UKRAINE in item_ids(places.get(place, {}), "P17") for place in item_ids(entity, "P19")
    )
    return (
        UKRAINE in citizenship
        or (bool(citizenship & FORMER_STATES) and born_in_ukraine)
        or "україн" in text(entity, "descriptions").lower()
    )


def search(client: httpx.Client, name: str, slug: str) -> tuple[list[str], str]:
    queries = [name, slug.replace("-", " ")]
    if name in SEARCH_HINTS:
        queries.append(SEARCH_HINTS[name])
    found: list[str] = []
    for query in queries:
        for lang in ("uk", "en"):
            params = {
                "action": "wbsearchentities",
                "search": query,
                "language": lang,
                "type": "item",
                "limit": "7",
            }
            found += [hit["id"] for hit in api(client, WIKIDATA_API, params)["search"]]
    if found:
        return list(dict.fromkeys(found)), "wbsearchentities"
    for query in queries:
        params = {
            "action": "query",
            "list": "search",
            "srsearch": f"{query} haswbstatement:P31={HUMAN}",
            "srlimit": "7",
        }
        found += [hit["title"] for hit in api(client, WIKIDATA_API, params)["query"]["search"]]
    return list(dict.fromkeys(found)), "full-text search"


def describe(entity: Json) -> str:
    label = text(entity, "labels") or text(entity, "labels", "en")
    description = text(entity, "descriptions") or text(entity, "descriptions", "en")
    return f"{label} — {description}"


def find_qid(client: httpx.Client, name: str, slug: str) -> tuple[str, str]:
    candidates, method = search(client, name, slug)
    if not candidates:
        return "", "no search results"
    entities = fetch_entities(client, candidates, "labels|descriptions|claims")
    places = fetch_entities(
        client, [p for e in entities.values() for p in item_ids(e, "P19")], "claims"
    )
    accepted = [
        qid
        for qid, entity in entities.items()
        if HUMAN in item_ids(entity, "P31")
        and is_artist(entity)
        and linked_to_ukraine(entity, places)
    ]
    if len(accepted) != 1:
        listed = ", ".join(accepted or candidates[:5])
        return "", f"{len(accepted)} verified of {len(candidates)} candidates ({listed})"
    return accepted[0], f"{method}: {describe(entities[accepted[0]])}"


def clean(raw: str) -> list[str]:
    paragraphs = []
    for paragraph in raw.split("\n"):
        paragraph = REFERENCES.sub("", STRESS_MARKS.sub("", paragraph))
        paragraph = DATE_SORT_KEYS.sub("", paragraph)
        paragraph = re.sub(r"\s+", " ", paragraph)
        paragraph = re.sub(r"\(\s*[,;:]\s*", "(", paragraph)
        paragraph = re.sub(r"\s*[,;:]\s*\)", ")", paragraph)
        paragraph = re.sub(r"\(\s*\)", "", paragraph)
        paragraph = re.sub(r"\(\s+", "(", paragraph)
        paragraph = re.sub(r"\s+([,.;:)])", r"\1", paragraph).strip()
        if paragraph:
            paragraphs.append(paragraph)
    return paragraphs


def sentences_within(paragraph: str, limit: int) -> str:
    end = 0
    for match in SENTENCE_END.finditer(paragraph):
        if match.start() + 1 > limit:
            break
        if not re.search(r"(^|\s)[A-ZА-ЯІЇЄҐ]$", paragraph[: match.start()]):
            end = match.start() + 1
    return paragraph[:end]


def excerpt(raw: str) -> str:
    kept: list[str] = []
    for paragraph in clean(raw):
        length = sum(len(p) + 2 for p in kept)
        if length + len(paragraph) > BIO_MAX:
            cut = sentences_within(paragraph, BIO_MAX - length)
            if cut:
                kept.append(cut)
            break
        kept.append(paragraph)
        if length + len(paragraph) >= BIO_MIN:
            break
    return "\n\n".join(kept)


def ukwiki_lead(client: httpx.Client, title: str) -> str:
    params = {
        "action": "query",
        "prop": "extracts",
        "exintro": "1",
        "explaintext": "1",
        "exsectionformat": "plain",
        "redirects": "1",
        "titles": title,
    }
    pages = api(client, UKWIKI_API, params)["query"]["pages"]
    lead: str = pages[0].get("extract", "")
    return lead


def enrich() -> None:
    with (RAW / "artists.csv").open(encoding="utf-8") as file:
        artists = list(csv.DictReader(file))
    with (RAW / "texts.csv").open(encoding="utf-8-sig") as file:
        csv_bios = {row["artist_name"]: row["wiki_text"] for row in csv.DictReader(file)}

    with httpx.Client(headers=HEADERS, timeout=30) as client:
        known = fetch_entities(
            client, [row["qid"] for row in artists if row["qid"]], "labels|descriptions|claims"
        )
        matches: dict[str, tuple[str, str, str]] = {}
        for row in artists:
            if row["name"] in NON_PERSONS:
                matches[row["name"]] = ("", "none", NON_PERSONS[row["name"]])
                continue
            rejected = ""
            if row["qid"]:
                entity = known[row["qid"]]
                if HUMAN in item_ids(entity, "P31") and is_artist(entity):
                    matches[row["name"]] = (row["qid"], "csv", "")
                    continue
                rejected = f"csv {row['qid']} rejected ({describe(entity)}); "
            qid, note = find_qid(client, row["name"], row["wikiart_slug"])
            matches[row["name"]] = (qid, "search" if qid else "none", rejected + note)
            print(f"{row['name']}: {qid or '-'} ({rejected}{note})")

        entities = fetch_entities(
            client, [qid for qid, _, _ in matches.values() if qid], "labels|claims|sitelinks"
        )
        linked = [
            target
            for entity in entities.values()
            for target in item_ids(entity, "P19") + item_ids(entity, "P135")
        ]
        labels = fetch_entities(client, linked, "labels")

        records = []
        for row in artists:
            qid, source, note = matches[row["name"]]
            entity = entities.get(qid, {})
            title = entity.get("sitelinks", {}).get("ukwiki", {}).get("title", "")
            bio = excerpt(ukwiki_lead(client, title)) if title else ""
            bio_source = "ukwiki" if bio else "none"
            # texts.csv was collected through the csv QID, so it is only as good as that QID.
            if not bio and source == "csv" and csv_bios.get(row["name"]):
                bio, bio_source = excerpt(csv_bios[row["name"]]), "texts_csv"
            births = item_ids(entity, "P19")
            is_person = "true" if qid else "false" if row["name"] in NON_PERSONS else ""
            records.append(
                {
                    "name": row["name"],
                    "wikidata_qid": qid,
                    "qid_source": source,
                    "is_person": is_person,
                    "name_uk": text(entity, "labels"),
                    "birth_year": year(entity, "P569"),
                    "death_year": year(entity, "P570"),
                    "birth_place_uk": text(labels[births[0]], "labels") if births else "",
                    "portrait_file": next(iter(statements(entity, "P18")), ""),
                    "movements_uk": "; ".join(
                        label
                        for movement in item_ids(entity, "P135")
                        if (label := text(labels[movement], "labels"))
                    ),
                    "bio_uk": bio,
                    "bio_source": bio_source,
                    "ukwiki_title": title,
                    "match_note": note,
                }
            )

    with OUT.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(f"Saved {len(records)} artists to {OUT}")


if __name__ == "__main__":
    enrich()
