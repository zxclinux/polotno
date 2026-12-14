import build_dataset
import collect_artists
import collect_texts
import collect_wikiart
import collect_wikidata
from utils import parse_args


def run(full=False, limit=None):
    print("\n=== Автори ===")
    collect_artists.run()
    print("\n=== Твори з WikiArt ===")
    collect_wikiart.run(full, limit)
    print("\n=== Твори з Wikidata ===")
    collect_wikidata.run(full, limit)
    print("\n=== Тексти ===")
    collect_texts.run(full, limit)
    print("\n=== Зображення і зведення ===")
    build_dataset.run()
    print("\nГотово.")


if __name__ == "__main__":
    args = parse_args()
    run(args.full, args.limit)
