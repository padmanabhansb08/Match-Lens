"""Embedding providers. All return L2-normalised float32 vectors, so cosine similarity == dot product
and pgvector's cosine distance (<=>) equals 1 - dot.

Real model : SentenceTransformerEmbedder (default sentence-transformers/all-MiniLM-L6-v2, 384-d, CPU).
Test only  : HashingEmbedder - deterministic bag-of-words hashing. It has no semantic knowledge and
             must NEVER be used for evaluation; its name says so.
"""
import hashlib
import re
import time
from collections import OrderedDict
from collections.abc import Sequence
from typing import Protocol

import numpy as np

EXPECTED_DIM = 384
DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class EmbeddingError(RuntimeError):
    pass


class Embedder(Protocol):
    model_name: str
    model_version: str
    dim: int

    def embed(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray: ...


def validate(vectors: np.ndarray, expected_dim: int = EXPECTED_DIM) -> np.ndarray:
    if vectors.ndim != 2 or vectors.shape[1] != expected_dim:
        raise EmbeddingError(f"expected (n, {expected_dim}) vectors, got {vectors.shape}")
    if not np.isfinite(vectors).all():
        raise EmbeddingError("embedding contains NaN/inf")
    return vectors.astype(np.float32, copy=False)


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str = DEFAULT_MODEL, device: str = "cpu") -> None:
        self.model_name, self.device = model_name, device
        self._model = None
        self.dim = EXPECTED_DIM
        self.model_version = "unloaded"

    def _load(self):  # type: ignore[no-untyped-def]
        if self._model is None:
            try:
                import sentence_transformers as st
                self._model = st.SentenceTransformer(self.model_name, device=self.device)
            except Exception as e:  # noqa: BLE001 - surface as one typed error for graceful degradation
                raise EmbeddingError(f"embedding model unavailable: {e}") from e
            self.model_version = f"sentence-transformers=={st.__version__}"
            getdim = (getattr(self._model, "get_embedding_dimension", None)
                      or self._model.get_sentence_embedding_dimension)
            self.dim = int(getdim())
        return self._model

    @property
    def max_tokens(self) -> int:
        return int(self._load().max_seq_length)

    def token_counts(self, texts: Sequence[str]) -> list[int]:
        tok = self._load().tokenizer
        return [len(tok(t, add_special_tokens=True)["input_ids"]) for t in texts]

    def embed(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        model = self._load()
        vecs = model.encode(list(texts), batch_size=batch_size, normalize_embeddings=True,
                            convert_to_numpy=True, show_progress_bar=False)
        return validate(np.asarray(vecs))  # DB column is vector(384): other dims are rejected


class HashingEmbedder:
    """TEST ONLY: deterministic, no semantics."""
    model_name = "test-only-hashing-embedder"
    model_version = "1"
    dim = EXPECTED_DIM

    def embed(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in re.findall(r"[a-z0-9]+", t.lower()):
                h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
                out[i, h % self.dim] += 1.0 if (h >> 20) & 1 else -1.0
            n = np.linalg.norm(out[i])
            if n:
                out[i] /= n
        return validate(out)


class CachedEmbedder:
    """LRU cache of single-text embeddings (query side). Tracks hits/misses and embed latency."""

    def __init__(self, inner: Embedder, capacity: int = 1024) -> None:
        self.inner, self.capacity = inner, capacity
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self.hits = self.misses = 0
        self.latencies_ms: list[float] = []

    @property
    def model_name(self) -> str:
        return self.inner.model_name

    @property
    def model_version(self) -> str:
        return self.inner.model_version

    @property
    def dim(self) -> int:
        return self.inner.dim

    def clear(self) -> None:
        self._cache.clear()

    def embed_one(self, text: str) -> np.ndarray:
        if text in self._cache:
            self.hits += 1
            self._cache.move_to_end(text)
            return self._cache[text]
        self.misses += 1
        t0 = time.perf_counter()
        vec = self.inner.embed([text])[0]
        self.latencies_ms.append((time.perf_counter() - t0) * 1000)
        self._cache[text] = vec
        if len(self._cache) > self.capacity:
            self._cache.popitem(last=False)
        return vec

    def embed(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        return validate(np.stack([self.embed_one(t) for t in texts]))
