"""Second-stage scoring. Rerankers return a relevance in ``[0, 1]`` per passage."""

from collections.abc import Sequence
from typing import Protocol

import numpy as np

from rag_recall.config import Settings
from rag_recall.text import content_words


class Reranker(Protocol):
    def score(self, query: str, passages: Sequence[str]) -> np.ndarray: ...


def _stem(word: str) -> str:
    return word[:-1] if len(word) > 3 and word.endswith("s") else word


class LexicalReranker:
    """Share of distinct query terms present in the passage. Model-free."""

    def score(self, query: str, passages: Sequence[str]) -> np.ndarray:
        terms = {_stem(w) for w in content_words(query)}
        if not terms:
            return np.zeros(len(passages))
        return np.array(
            [len(terms & {_stem(w) for w in content_words(p)}) / len(terms) for p in passages]
        )


class CrossEncoderReranker:
    def __init__(self, model: str, cache_dir: str) -> None:
        try:
            from fastembed.rerank.cross_encoder import TextCrossEncoder
        except ImportError as exc:  # pragma: no cover - depends on the install
            hint = 'pip install "rag-recall[local]"'
            raise RuntimeError(f"install local models with: {hint}") from exc
        self._model = TextCrossEncoder(model_name=model, cache_dir=cache_dir)

    def score(self, query: str, passages: Sequence[str]) -> np.ndarray:
        if not passages:
            return np.zeros(0)
        logits = np.array(list(self._model.rerank(query, list(passages))), dtype=np.float64)
        return 1.0 / (1.0 + np.exp(-logits))


def build_reranker(settings: Settings) -> Reranker | None:
    if settings.reranker == "none":
        return None
    if settings.reranker == "lexical":
        return LexicalReranker()
    return CrossEncoderReranker(settings.rerank_model, str(settings.model_cache_dir))
