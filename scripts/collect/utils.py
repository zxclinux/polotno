import argparse
import json
import re
import time
import unicodedata

import pandas as pd
import requests
from tqdm import tqdm

import settings

session = requests.Session()
session.headers.update(settings.HEADERS)


def normalize(text):
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9 ]", "", text.lower()).strip()


def fetch(url, retries=3, **kwargs):
    kwargs.setdefault("timeout", 60)
    for attempt in range(retries):
        time.sleep(settings.REQUEST_DELAY)
        try:
            return session.get(url, **kwargs)
        except requests.RequestException as error:
            last_error = error
            time.sleep(2 * (attempt + 1))
    raise last_error


def run_sparql(query, retries=4):
    headers = {"Accept": "application/sparql-results+json"}
    last_error = None
    for attempt in range(retries):
        time.sleep(settings.REQUEST_DELAY)
        try:
            response = session.post(settings.WIKIDATA_SPARQL, data={"query": query},
                                    headers=headers, timeout=180)
            if response.status_code in (429, 500, 502, 503, 504):
                last_error = f"HTTP {response.status_code}"
            else:
                response.raise_for_status()
                return json.loads(response.text, strict=False)["results"]["bindings"]
        except requests.RequestException as error:
            last_error = error
        time.sleep(2 ** attempt * 2)
    raise RuntimeError(f"SPARQL-запит не вдався після {retries} спроб: {last_error}")


def extract_year(*values):
    for value in values:
        if isinstance(value, str):
            match = re.search(r"1[2-9]\d{2}|20\d{2}", value)
            if match:
                return match.group()
    return None


def append_rows(path, rows):
    if not rows:
        return
    is_new = not path.exists() or path.stat().st_size == 0
    pd.DataFrame(rows).to_csv(path, mode="a", header=is_new, index=False, encoding="utf-8-sig")


def load_done(path):
    if not path.exists():
        return set()
    return set(path.read_text(encoding="utf-8").split())


def mark_done(path, key):
    with open(path, "a", encoding="utf-8") as file:
        file.write(f"{key}\n")


def select_artists(key, full, limit):
    artists = pd.read_csv(settings.ARTISTS_CSV)
    artists = artists[artists[key].notna()]
    if limit:
        return artists.head(limit)
    if not full and settings.SAMPLE_MODE:
        return artists.head(settings.SAMPLE_SIZE)
    return artists


def process_artists(key, output_path, collect, full=False, limit=None, label=None):
    done_path = output_path.with_suffix(".done")
    done = load_done(done_path)
    artists = select_artists(key, full, limit)
    artists = artists[~artists[key].astype(str).isin(done)]
    print(f"До обробки: {len(artists)} авторів (вже зроблено: {len(done)})")

    failures = 0
    for _, artist in tqdm(artists.iterrows(), total=len(artists), desc=label):
        try:
            append_rows(output_path, collect(artist))
            mark_done(done_path, artist[key])
            failures = 0
        except Exception as error:
            failures += 1
            print(f"\n  ! {artist['name']}: {error}")
            if failures >= 3:
                print("Схоже, зникла мережа. Перезапусти скрипт пізніше — "
                      "він продовжить з цього місця.")
                break

    print("Готово:", output_path)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="усі автори, ігнорує SAMPLE_MODE")
    parser.add_argument("--limit", type=int, help="лише перші N авторів")
    return parser.parse_args()
