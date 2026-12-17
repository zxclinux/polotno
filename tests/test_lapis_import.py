import pandas as pd

from scripts.lapis import match_overlap, wikiart_key


def test_wikiart_key() -> None:
    url = (
        "https://uploads6.wikiart.org/images/abraham-manievich/"
        "vinnytsia-yerusalymka-district-1905.jpg!Large.jpg"
    )

    assert wikiart_key(url) == ("abraham-manievich", "vinnytsia-yerusalymka-district-1905")
    assert wikiart_key("https://commons.wikimedia.org/wiki/File:X.jpg") is None


def test_match_by_url_then_title() -> None:
    artists = pd.DataFrame(
        {
            "name": ["Ivan Aivazovsky", "Ilya Repin"],
            "wikiart_slug": ["ivan-aivazovsky", "ilya-repin"],
        }
    )
    works = pd.DataFrame(
        {
            "id": [1, 2, 3],
            "artist_name": ["Ivan Aivazovsky", "Ivan Aivazovsky", "Ilya Repin"],
            "title": ["Ninth Wave", "Moonlight", "Barge Haulers"],
            "image_url": [
                "https://uploads1.wikiart.org/images/ivan-aivazovsky/the-ninth-wave-1850.jpg!Large.jpg",
                None,
                "https://uploads1.wikiart.org/images/ilya-repin/barge-haulers.jpg!Large.jpg",
            ],
        }
    )
    images = pd.DataFrame(
        {
            "image_id": [10, 11, 12, 13],
            "artist": ["ivan-aivazovsky", "ivan-aivazovsky", "claude-monet", "ivan-aivazovsky"],
            "title": [
                "the-ninth-wave-1850.jpg",
                "moonlight-1849.jpg",
                "barge-haulers.jpg",
                "the-ninth-wave-1850.jpg",
            ],
        }
    )

    matched = match_overlap(images, works, artists)

    assert dict(zip(matched.lapis_image_id, matched.artwork_id, strict=True)) == {
        10: 1,
        11: 2,
        13: 1,
    }
    assert matched.lapis_image_id.is_unique


def test_overlap_keeps_only_the_same_picture() -> None:
    import numpy as np

    from app.ml.embeddings import Embeddings
    from scripts.lapis import verified_overlap

    catalog = Embeddings(
        ids=np.array([1, 2], dtype=np.int64),
        clip=np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        pca=np.zeros((2, 2), dtype=np.float32),
    )
    lapis = {
        10: np.array([0.99, 0.14], dtype=np.float32),
        11: np.array([1.0, 0.0], dtype=np.float32),
        13: np.array([0.9, 0.44], dtype=np.float32),
    }
    overlap = pd.DataFrame({"lapis_image_id": [10, 11, 12, 13], "artwork_id": [1, 2, 1, 1]})

    kept = verified_overlap(overlap, lapis, catalog)

    assert kept.lapis_image_id.tolist() == [10]
