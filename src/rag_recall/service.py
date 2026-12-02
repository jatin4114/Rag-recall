"""Application service shared by the CLI, the HTTP API and the evaluator."""

import logging
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field

import numpy as np

from rag_recall.cache import SemanticCache
from rag_recall.config import Settings
from rag_recall.embeddings import Embedder, build_embedder
from rag_recall.generation.citations import check_citations
from rag_recall.generation.llm import LLM, LLMError, build_llm, complete
from rag_recall.generation.prompts import ABSTAIN, answer_messages, expand_messages
from rag_recall.ingest.pipeline import Indexer
from rag_recall.memory import SessionStore, condense
from rag_recall.models import ScoredChunk
from rag_recall.retrieval.rerank import Reranker, build_reranker
from rag_recall.retrieval.retriever import Passage, RetrievalOptions, Retriever
from rag_recall.store import Store

log = logging.getLogger(__name__)


@dataclass
class Source:
    number: int
    source: str
    title: str
    heading: str
    text: str
    score: float

    @classmethod
    def from_passage(cls, passage: Passage) -> "Source":
        chunk = passage.chunk
        return cls(
            passage.number, chunk.source, chunk.title, chunk.heading, passage.text, passage.score
        )


@dataclass
class Answer:
    question: str
    standalone_question: str
    text: str
    sources: list[Source]
    cited: list[int] = field(default_factory=list)
    invalid_citations: list[int] = field(default_factory=list)
    groundedness: float = 0.0
    abstained: bool = False
    cached: bool = False
    timings_ms: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def _elapsed(since: float) -> float:
    return round((time.perf_counter() - since) * 1000, 1)


class RagService:
    def __init__(
        self,
        settings: Settings,
        store: Store,
        embedder: Embedder,
        reranker: Reranker | None,
        llm: LLM,
        sessions: SessionStore,
    ) -> None:
        self.settings = settings
        self.store = store
        self.embedder = embedder
        self.llm = llm
        self.sessions = sessions
        self.indexer = Indexer(store, embedder, settings.chunk_tokens, settings.chunk_overlap)
        self.retriever = Retriever(
            store,
            embedder,
            reranker,
            RetrievalOptions(
                candidate_k=settings.candidate_k,
                top_k=settings.top_k,
                rrf_k=settings.rrf_k,
                mmr_lambda=settings.mmr_lambda,
            ),
        )
        self.cache = SemanticCache(settings.cache_threshold) if settings.cache_enabled else None

    @classmethod
    def create(cls, settings: Settings | None = None) -> "RagService":
        settings = settings or Settings()
        return cls(
            settings,
            Store(settings.db_path),
            build_embedder(settings),
            build_reranker(settings),
            build_llm(settings),
            SessionStore(settings.db_path),
        )

    def close(self) -> None:
        self.store.close()
        self.sessions.close()

    def _variants(self, question: str) -> list[str]:
        if not self.settings.multi_query or not getattr(self.llm, "can_rewrite", True):
            return []
        try:
            reply = complete(self.llm, expand_messages(question))
        except LLMError as exc:
            log.warning("query expansion failed: %s", exc)
            return []
        return [line.strip("-*0123456789. \t") for line in reply.splitlines() if line.strip()][:3]

    def _vouched(self, result: ScoredChunk) -> bool:
        """Either signal can vouch for a hit: cross-encoders score some paraphrases near zero."""
        return (
            result.score >= self.settings.min_relevance
            or result.signals.get("dense", -1.0) >= self.settings.min_similarity
        )

    def retrieve(self, question: str) -> list[Passage]:
        """Passages for a standalone question; empty when nothing is relevant enough."""
        if self.store.get_meta("embedder") is not None:
            self.store.ensure_embedder(self.embedder.name)
        results = self.retriever.search(question, self._variants(question))
        if self.retriever.reranker:
            results = [r for r in results if self._vouched(r)]
        return self.retriever.assemble(
            results, self.settings.context_tokens, self.settings.neighbor_window
        )

    def ask_stream(self, question: str, session_id: str | None = None) -> Iterator[dict]:
        """Yield ``sources``, then ``token`` events, then one ``done`` event with the Answer."""
        started = time.perf_counter()
        history = self.sessions.history(session_id) if session_id else []
        standalone = condense(question, history, self.llm)
        vector = self.embedder.embed_query(standalone) if self.cache else np.empty(0)
        version = self.store.version

        if self.cache:
            hit: Answer | None = self.cache.get(standalone, vector, version)
            if hit:
                answer = Answer(
                    **{
                        **vars(hit),
                        "question": question,
                        "cached": True,
                        "timings_ms": {"total": _elapsed(started)},
                    }
                )
                yield {"type": "sources", "sources": [asdict(s) for s in answer.sources]}
                yield {"type": "token", "text": answer.text}
                self._remember(session_id, question, answer.text)
                yield {"type": "done", "answer": answer.to_dict()}
                return

        passages = self.retrieve(standalone)
        timings = {"retrieval": _elapsed(started)}
        sources = [Source.from_passage(p) for p in passages]
        yield {"type": "sources", "sources": [asdict(s) for s in sources]}

        generating = time.perf_counter()
        pieces: list[str] = []
        if passages:
            for piece in self.llm.stream(answer_messages(standalone, passages)):
                if piece:
                    pieces.append(piece)
                    yield {"type": "token", "text": piece}
        text = "".join(pieces).strip()
        if not text:
            text = ABSTAIN
            yield {"type": "token", "text": text}
        timings["generation"] = _elapsed(generating)
        timings["total"] = _elapsed(started)

        abstained = text.rstrip(".").lower().startswith(ABSTAIN.rstrip(".").lower())
        report = check_citations(text, passages)
        answer = Answer(
            question=question,
            standalone_question=standalone,
            text=text,
            sources=sources,
            cited=[] if abstained else report.cited,
            invalid_citations=report.invalid,
            groundedness=0.0 if abstained else round(report.groundedness, 3),
            abstained=abstained,
            timings_ms=timings,
        )
        if self.cache and not abstained:
            self.cache.put(standalone, vector, version, answer)
        self._remember(session_id, question, text)
        yield {"type": "done", "answer": answer.to_dict()}

    def ask(self, question: str, session_id: str | None = None) -> Answer:
        for event in self.ask_stream(question, session_id):
            if event["type"] == "done":
                data = event["answer"]
                return Answer(**{**data, "sources": [Source(**s) for s in data["sources"]]})
        raise RuntimeError("answer stream ended early")  # pragma: no cover

    def _remember(self, session_id: str | None, question: str, answer: str) -> None:
        if session_id:
            self.sessions.add_turn(session_id, question, answer)
