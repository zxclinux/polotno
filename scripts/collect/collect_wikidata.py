import settings
from utils import extract_year, parse_args, process_artists, run_sparql


def value(row, field):
    return row.get(field, {}).get("value")


def collect(artist):
    query = f"""
    SELECT ?work ?workLabel ?image ?inception ?movementLabel ?genreLabel WHERE {{
      ?work wdt:P170 wd:{artist["qid"]} ; wdt:P31 wd:{settings.PAINTING} .
      OPTIONAL {{ ?work wdt:P18 ?image }}
      OPTIONAL {{ ?work wdt:P571 ?inception }}
      OPTIONAL {{ ?work wdt:P135 ?movement }}
      OPTIONAL {{ ?work wdt:P136 ?genre }}
      SERVICE wikibase:label {{ bd:serviceParam wikibase:language "uk,en". }}
    }}"""
    return [{
        "wd_item": value(row, "work").rsplit("/", 1)[-1],
        "title": value(row, "workLabel"),
        "image_url": value(row, "image"),
        "year": extract_year(value(row, "inception")),
        "movement": value(row, "movementLabel"),
        "genre": value(row, "genreLabel"),
        "artist_qid": artist["qid"],
        "artist_name": artist["name"],
        "source": "wikidata",
    } for row in run_sparql(query)]


def run(full=False, limit=None):
    process_artists("qid", settings.WIKIDATA_CSV, collect, full, limit, "Wikidata")


if __name__ == "__main__":
    args = parse_args()
    run(args.full, args.limit)
