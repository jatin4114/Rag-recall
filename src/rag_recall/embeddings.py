"""Embedding backends. All return L2-normalised float32 vectors."""

import hashlib
from collections.abc import Sequence
from typing import Protocol

import numpy as np

from rag_recall.config import Settings
from rag_recall.text import content_words


class Embedder(Protocol):
    name: str

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


def normalize(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
    return matrix / np.where(norms == 0, 1, norms)


class HashingEmbedder:
    """Feature-hashed bag of words and character trigrams.

    Needs no model download, so tests and CI are hermetic. It captures lexical
    overlap only and is not a substitute for a learned embedding model.
    """

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim
        self.name = f"hashing-{dim}"

    def _vector(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dim, dtype=np.float32)
        for word in content_words(text):
            padded = f"#{word}#"
            features = [(word, 1.0)] + [(padded[i : i + 3], 0.3) for i in range(len(padded) - 2)]
            for feature, weight in features:
                digest = hashlib.blake2b(feature.encode(), digest_size=8).digest()
                value = int.from_bytes(digest, "big")
                vector[value % self.dim] += weight if value >> 63 else -weight
        return vector

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)
        return normalize(np.stack([self._vector(t) for t in texts]))

    def embed_query(self, text: str) -> np.ndarray:
        return normalize(self._vector(text))


class FastEmbedEmbedder:
    """Local ONNX embedding model through ``fastembed``."""

    def __init__(self, model: str, cache_dir: str) -> None:
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:  # pragma: no cover - depends on the install
            hint = 'pip install "rag-recall[local]"'
            raise RuntimeError(f"install local models with: {hint}") from exc
        self.name = model
        self._model = TextEmbedding(model_name=model, cache_dir=cache_dir)

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        return normalize(np.stack(list(self._model.passage_embed(list(texts)))))

    def embed_query(self, text: str) -> np.ndarray:
        return normalize(next(iter(self._model.query_embed(text))))


def build_embedder(settings: Settings) -> Embedder:
    if settings.embedder == "hashing":
        return HashingEmbedder()
    return FastEmbedEmbedder(settings.embed_model, str(settings.model_cache_dir))
