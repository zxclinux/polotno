from pathlib import Path

DATA_DIR = Path("polotno_data")
IMAGES_DIR = DATA_DIR / "images"
IMAGES_DIR.mkdir(parents=True, exist_ok=True)

UKRAINE = "Q212"
PAINTER = "Q1028181"
PAINTING = "Q3305213"
WIKIDATA_SPARQL = "https://query.wikidata.org/sparql"

CONTACT = "dmytro.korolchuk.shi.2023@lpnu.ua"
HEADERS = {"User-Agent": f"PolotnoDatasetBot/1.0 (academic project; {CONTACT})"}
REQUEST_DELAY = 0.5

SAMPLE_MODE = False
SAMPLE_SIZE = 5

ARTISTS_CSV = DATA_DIR / "artists.csv"
WIKIART_CSV = DATA_DIR / "wikiart_works.csv"
WIKIDATA_CSV = DATA_DIR / "wikidata_works.csv"
TEXTS_CSV = DATA_DIR / "texts.csv"
ARTWORKS_CSV = DATA_DIR / "artworks.csv"
ARTWORKS_PARQUET = DATA_DIR / "artworks.parquet"
