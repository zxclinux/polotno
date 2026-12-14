import io

import imagehash
import pandas as pd
from PIL import Image
from tqdm import tqdm

import settings
from utils import fetch, normalize

COLUMNS = ["artist_qid", "artist_name", "title", "year", "style", "genre",
           "movement", "image_url", "source"]
MAX_FAILURES_IN_ROW = 20
MAX_HASH_DISTANCE = 5


def load_works():
    sources = [path for path in (settings.WIKIART_CSV, settings.WIKIDATA_CSV) if path.exists()]
    if not sources:
        raise SystemExit("Немає вхідних даних. Спочатку запусти collect_wikiart.py.")
    works = pd.concat([pd.read_csv(path) for path in sources], ignore_index=True)
    works = works.reindex(columns=COLUMNS)
    works["year"] = pd.to_numeric(works["year"], errors="coerce")
    return works


def download_image(url, path):
    if path.exists():
        try:
            return str(imagehash.phash(Image.open(path))), True
        except OSError:
            pass

    candidates = [url]
    if "!" in url:
        candidates.append(url.split("!")[0])

    network_error = False
    for candidate in candidates:
        try:
            response = fetch(candidate, retries=1)
            if response.status_code == 404:
                continue
            if response.status_code == 429:
                network_error = True
                continue
            response.raise_for_status()
            image = Image.open(io.BytesIO(response.content)).convert("RGB")
            image.save(path, "JPEG", quality=90)
            return str(imagehash.phash(image)), True
        except Exception:
            network_error = True
    return None, not network_error


def remove_duplicates(works):
    kept = []
    for _, group in works.groupby("artist_name", dropna=False):
        seen_titles, seen_hashes = set(), []
        for _, work in group.iterrows():
            key = (work["title_norm"], work["year"])
            if key in seen_titles:
                continue
            image_hash = imagehash.hex_to_hash(work["phash"]) if pd.notna(work["phash"]) else None
            if image_hash is not None and any(image_hash - seen <= MAX_HASH_DISTANCE
                                              for seen in seen_hashes):
                continue
            seen_titles.add(key)
            if image_hash is not None:
                seen_hashes.append(image_hash)
            kept.append(work)
    return pd.DataFrame(kept).reset_index(drop=True)


def run():
    works = load_works()
    works["title_norm"] = works["title"].map(normalize)
    print("Творів до дедуплікації:", len(works))

    hashes = [None] * len(works)
    paths = [None] * len(works)
    failures = 0
    for i, url in enumerate(tqdm(works["image_url"], desc="Зображення")):
        if not (isinstance(url, str) and url.startswith("http")):
            continue
        path = settings.IMAGES_DIR / f"{i}.jpg"
        image_hash, ok = download_image(url, path)
        if image_hash:
            hashes[i], paths[i] = image_hash, str(path)
        failures = 0 if ok else failures + 1
        if failures >= MAX_FAILURES_IN_ROW:
            print("\nЗабагато збоїв поспіль — зберігаю те, що є. "
                  "Перезапусти build_dataset.py пізніше, він докачає решту.")
            print("Зображень є зараз:", sum(p is not None for p in paths))
            break

    works["phash"] = hashes
    works["image_path"] = paths

    dataset = remove_duplicates(works)
    dataset.to_csv(settings.ARTWORKS_CSV, index=False)
    try:
        dataset.to_parquet(settings.ARTWORKS_PARQUET, index=False)
    except ImportError:
        print("Parquet не збережено: не встановлено pyarrow")

    print("Після дедуплікації:", len(dataset), "творів,",
          dataset.image_path.notna().sum(), "із зображенням")
    print("Збережено", settings.ARTWORKS_CSV)


if __name__ == "__main__":
    run()
