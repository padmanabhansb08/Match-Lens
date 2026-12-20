import numpy as np
import pytest

from app.embeddings.service import (
    EXPECTED_DIM,
    CachedEmbedder,
    EmbeddingError,
    HashingEmbedder,
    SentenceTransformerEmbedder,
    validate,
)


def test_hashing_embedder_is_normalised_and_deterministic():
    e = HashingEmbedder()
    a = e.embed(["python backend api", "python backend api"])
    assert a.shape == (2, EXPECTED_DIM) and np.allclose(np.linalg.norm(a, axis=1), 1.0, atol=1e-5)
    assert np.array_equal(a[0], a[1])


def test_cosine_equals_dot_for_normalised_vectors():
    e = HashingEmbedder()
    a, b = e.embed(["react typescript", "react javascript"])
    cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    assert cos == pytest.approx(float(a @ b), abs=1e-5)


def test_validate_rejects_wrong_dim_and_nan():
    with pytest.raises(EmbeddingError):
        validate(np.zeros((2, 10), dtype=np.float32))
    bad = np.zeros((1, EXPECTED_DIM), dtype=np.float32)
    bad[0, 0] = np.nan
    with pytest.raises(EmbeddingError):
        validate(bad)


def test_cache_hits_and_lru_eviction():
    c = CachedEmbedder(HashingEmbedder(), capacity=2)
    c.embed_one("a")
    c.embed_one("a")
    c.embed_one("b")
    c.embed_one("c")      # evicts "a"
    c.embed_one("a")      # miss again
    assert (c.hits, c.misses) == (1, 4) and len(c.latencies_ms) == 4


def test_missing_model_degrades_to_typed_error():
    e = SentenceTransformerEmbedder(model_name="definitely/not-a-real-model-xyz")
    with pytest.raises(EmbeddingError):
        e.embed(["x"])


def test_real_model_smoke_related_text_is_closer():
    """Needs the downloaded all-MiniLM-L6-v2 model; skipped when unavailable."""
    e = SentenceTransformerEmbedder()
    try:
        v = e.embed(["Build chatbots with large language models", "Create conversational AI assistants",
                     "Quarterly tax filing for small businesses"])
    except EmbeddingError:
        pytest.skip("embedding model unavailable")
    assert v.shape == (3, EXPECTED_DIM)
    assert float(v[0] @ v[1]) > float(v[0] @ v[2]) + 0.2
