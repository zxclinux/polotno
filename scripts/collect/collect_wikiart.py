import settings
from utils import extract_year, fetch, parse_args, process_artists

API_URL = "https://www.wikiart.org/en/App/Painting"


def fetch_json(url, **params):
    try:
        return fetch(url, params=params).json()
    except ValueError:
        return None


def collect(artist):
    paintings = fetch_json(f"{API_URL}/PaintingsByArtist", artistUrl=artist["wikiart_slug"], json=2)
    rows = []
    for painting in paintings or []:
        painting_id = painting.get("contentId")
        title, image = painting.get("title"), painting.get("image")
        style, genre = painting.get("style"), painting.get("genre")
        year = painting.get("completitionYear") or extract_year(title)

        if not style and painting_id:
            details = fetch_json(f"{API_URL}/ImageJson/{painting_id}") or {}
            style = details.get("style") or style
            genre = details.get("genre") or genre
            image = details.get("image") or image

        rows.append({
            "wikiart_slug": artist["wikiart_slug"],
            "artist_qid": artist["qid"],
            "artist_name": artist["name"],
            "wikiart_id": painting_id,
            "title": title,
            "year": year,
            "style": style,
            "genre": genre,
            "image_url": image,
            "source": "wikiart",
        })
    return rows


def run(full=False, limit=None):
    process_artists("wikiart_slug", settings.WIKIART_CSV, collect, full, limit, "WikiArt")


if __name__ == "__main__":
    args = parse_args()
    run(args.full, args.limit)
