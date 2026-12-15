import numpy as np

from app.ml.embeddings import load_embeddings


def test_embeddings_are_aligned_and_normalized() -> None:
    embeddings = load_embeddings()
    n = len(embeddings.ids)

    assert embeddings.clip.shape == (n, 512)
    assert embeddings.pca.shape == (n, 50)
    assert np.all(np.diff(embeddings.ids) > 0)
    np.testing.assert_allclose(np.linalg.norm(embeddings.clip, axis=1), 1.0, atol=1e-5)


def test_clip_is_centered() -> None:
    clip = load_embeddings().clip

    assert np.linalg.norm(clip.mean(axis=0)) < 0.05
    np.testing.assert_allclose(np.linalg.norm(clip, axis=1), 1.0, atol=1e-5)
