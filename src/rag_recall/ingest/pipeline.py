"""Incremental indexing: unchanged documents are skipped, removed ones can be pruned."""

import logging
from dataclasses import dataclass, field
from pathlib import Path

from rag_recall.embeddings import Embedder
from rag_recall.ingest.chunking import chunk_document
from rag_recall.ingest.loaders import iter_files, load_bytes
from rag_recall.models import Document
from rag_recall.store import Store, content_hash

log = logging.getLogger(__name__)


@dataclass
class IngestReport:
    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)
    chunks: int = 0


class Indexer:
    def __init__(
        self, store: Store, embedder: Embedder, chunk_tokens: int = 220, overlap: int = 40
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.chunk_tokens = chunk_tokens
        self.overlap = overlap

    def add(self, document: Document, report: IngestReport | None = None) -> IngestReport:
        report = report or IngestReport()
        self.store.ensure_embedder(self.embedder.name)
        # Chunking settings are part of the hash so that changing them re-indexes.
        digest = content_hash(document, salt=f"{self.chunk_tokens}:{self.overlap}")
        previous = self.store.document_hash(document.source)
        if previous == digest:
            report.skipped.append(document.source)
            return report
        chunks = chunk_document(document, self.chunk_tokens, self.overlap)
        if not chunks:
            report.failed[document.source] = "no extractable text"
            return report
        vectors = self.embedder.embed_documents([c.indexed_text for c in chunks])
        self.store.upsert_document(document, digest, chunks, vectors)
        (report.updated if previous else report.added).append(document.source)
        report.chunks += len(chunks)
        return report

    def add_path(self, path: Path, prune: bool = False) -> IngestReport:
        """Index a file or directory. ``prune`` drops documents no longer on disk."""
        if prune and not path.is_dir():
            raise ValueError("prune requires a directory")
        report = IngestReport()
        seen: set[str] = set()
        for file, source in iter_files(path):
            seen.add(source)
            try:
                self.add(load_bytes(file.name, file.read_bytes(), source), report)
            except Exception as exc:  # one broken file must not abort the batch
                log.warning("failed to ingest %s: %s", source, exc)
                report.failed[source] = str(exc)
        if prune:
            for entry in self.store.documents():
                if entry["source"] not in seen:
                    self.store.delete_document(entry["source"])
                    report.removed.append(entry["source"])
        return report
