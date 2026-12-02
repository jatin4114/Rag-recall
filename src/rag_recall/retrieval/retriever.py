"""The retrieval pipeline.

query variants -> dense + keyword candidates -> RRF -> rerank -> MMR -> context
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from rag_recall.embeddings import Embedder
from rag_recall.models import Chunk, ScoredChunk
from rag_recall.retrieval.fusion import mmr, reciprocal_rank_fusion
from rag_recall.retrieval.rerank import Reranker
from rag_recall.store import Store
from rag_recall.text import estimate_tokens

Mode = Literal["hybrid", "dense", "keyword"]


@dataclass(frozen=True)
class RetrievalOptions:
    mode: Mode = "hybrid"
    candidate_k: int = 30
    top_k: int = 5
    rrf_k: int = 60
    mmr_lambda: float = 0.75


@dataclass(frozen=True)
class Passage:
    """A block of context shown to the model and cited as ``[n]``."""

    number: int
    chunk: Chunk
    text: str
    score: float


class Retriever:
    def __init__(
        self,
        store: Store,
        embedder: Embedder,
        reranker: Reranker | None = None,
        options: RetrievalOptions | None = None,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.reranker = reranker
        self.options = options or RetrievalOptions()

    def search(self, query: str, variants: Sequence[str] = ()) -> list[ScoredChunk]:
        """Return the best chunks for ``query``; ``variants`` only widen the candidate pool."""
        options = self.options
        rankings: list[list[int]] = []
        similarity: dict[int, float] = {}
        for text in dict.fromkeys([query, *variants]):
            if options.mode != "keyword":
                hits = self.store.search_dense(self.embedder.embed_query(text), options.candidate_k)
                rankings.append([i for i, _ in hits])
                for chunk_id, score in hits:
                    similarity[chunk_id] = max(score, similarity.get(chunk_id, -1.0))
            if options.mode != "dense":
                rankings.append(
                    [i for i, _ in self.store.search_keyword(text, options.candidate_k)]
                )

        fused = reciprocal_rank_fusion(rankings, options.rrf_k)
        ids = list(fused)[: options.candidate_k]
        if not ids:
            return []
        chunks = self.store.get_chunks(ids)
        if self.reranker:
            relevance = self.reranker.score(query, [chunks[i].indexed_text for i in ids])
        else:
            relevance = np.array([fused[i] for i in ids])

        order = np.argsort(-relevance, kind="stable")
        ids = [ids[i] for i in order]
        relevance = relevance[order]
        picked = mmr(relevance, self.store.vectors_for(ids), options.top_k, options.mmr_lambda)

        results = []
        for index in picked:
            chunk_id = ids[index]
            signals = {"rrf": fused[chunk_id]}
            if chunk_id in similarity:
                signals["dense"] = similarity[chunk_id]
            if self.reranker:
                signals["rerank"] = float(relevance[index])
            results.append(ScoredChunk(chunks[chunk_id], float(relevance[index]), signals))
        return sorted(results, key=lambda r: -r.score)

    def assemble(
        self, results: Sequence[ScoredChunk], budget: int, window: int = 1
    ) -> list[Passage]:
        """Expand hits with their neighbours and pack them into a token budget."""
        passages: list[Passage] = []
        used: set[int] = set()
        remaining = budget
        for result in results:
            if result.chunk.id in used:
                continue
            group = [
                c for c in self.store.neighbours(result.chunk, window) if c.id not in used
            ] or [result.chunk]
            text = _stitch([c.text for c in group])
            if estimate_tokens(text) > remaining:
                group, text = [result.chunk], result.chunk.text
            if estimate_tokens(text) > remaining and passages:
                continue
            used.update(c.id for c in group if c.id is not None)
            remaining -= estimate_tokens(text)
            passages.append(Passage(len(passages) + 1, result.chunk, text, result.score))
        return passages


def _stitch(texts: Sequence[str]) -> str:
    """Join consecutive chunks, dropping the text repeated by chunk overlap."""
    merged = texts[0]
    for text in texts[1:]:
        limit = min(len(merged), len(text))
        shared = next((n for n in range(limit, 15, -1) if merged.endswith(text[:n])), 0)
        merged += text[shared:] if shared else "\n" + text
    return merged
