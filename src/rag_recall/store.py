"""SQLite persistence: documents, chunks, vectors and an FTS5 keyword index.

Dense search is an exact scan over an in-memory matrix, rebuilt when the index
changes. That is accurate and fast up to roughly a few hundred thousand chunks.
"""

import hashlib
import json
import sqlite3
import threading
from collections.abc import Iterable, Sequence
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from rag_recall.models import Chunk, Document
from rag_recall.text import content_words

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY,
    source TEXT NOT NULL UNIQUE,
    title TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    metadata TEXT NOT NULL DEFAULT '{}',
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY,
    document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    ordinal INTEGER NOT NULL,
    heading TEXT NOT NULL,
    text TEXT NOT NULL,
    embedding BLOB NOT NULL,
    UNIQUE (document_id, ordinal)
);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(body, tokenize = 'porter unicode61');
CREATE TRIGGER IF NOT EXISTS chunks_fts_delete AFTER DELETE ON chunks BEGIN
    DELETE FROM chunks_fts WHERE rowid = old.id;
END;
"""

_SELECT = """
SELECT c.id, c.document_id, c.ordinal, c.heading, c.text, d.source, d.title
FROM chunks c JOIN documents d ON d.id = c.document_id
"""


class EmbeddingMismatchError(RuntimeError):
    pass


def content_hash(document: Document, salt: str = "") -> str:
    payload = "\x1f".join([salt, document.title, document.text])
    return hashlib.sha256(payload.encode()).hexdigest()


def _chunk(row: sqlite3.Row) -> Chunk:
    return Chunk(
        id=row["id"],
        document_id=row["document_id"],
        ordinal=row["ordinal"],
        heading=row["heading"],
        text=row["text"],
        source=row["source"],
        title=row["title"],
    )


class Store:
    def __init__(self, path: Path | str) -> None:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA foreign_keys = ON")
        self._db.execute("PRAGMA journal_mode = WAL")
        self._db.executescript(SCHEMA)
        self._lock = threading.RLock()
        self._matrix: tuple[int, np.ndarray, np.ndarray] | None = None

    def close(self) -> None:
        self._db.close()

    @contextmanager
    def transaction(self):
        with self._lock, self._db:
            yield self._db

    def _query(self, sql: str, params: Sequence = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._db.execute(sql, params).fetchall()

    def get_meta(self, key: str) -> str | None:
        rows = self._query("SELECT value FROM meta WHERE key = ?", (key,))
        return rows[0]["value"] if rows else None

    @property
    def version(self) -> int:
        """Increments on every content change; used to invalidate caches."""
        return int(self.get_meta("version") or 0)

    def _bump(self, db: sqlite3.Connection) -> None:
        db.execute(
            "INSERT INTO meta VALUES ('version', '1') "
            "ON CONFLICT(key) DO UPDATE SET value = CAST(value AS INTEGER) + 1"
        )

    def ensure_embedder(self, name: str) -> None:
        """Vectors from different models are not comparable, so refuse to mix them."""
        with self.transaction() as db:
            db.execute("INSERT OR IGNORE INTO meta VALUES ('embedder', ?)", (name,))
        current = self.get_meta("embedder")
        if current != name:
            raise EmbeddingMismatchError(
                f"index was built with '{current}' but '{name}' is configured; "
                "run `rag-recall reset` and ingest again"
            )

    def document_hash(self, source: str) -> str | None:
        rows = self._query("SELECT content_hash FROM documents WHERE source = ?", (source,))
        return rows[0]["content_hash"] if rows else None

    def upsert_document(
        self, document: Document, digest: str, chunks: Sequence[Chunk], vectors: np.ndarray
    ) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("every chunk needs exactly one vector")
        with self.transaction() as db:
            db.execute("DELETE FROM documents WHERE source = ?", (document.source,))
            document_id = db.execute(
                "INSERT INTO documents (source, title, content_hash, metadata) VALUES (?, ?, ?, ?)",
                (document.source, document.title, digest, json.dumps(document.metadata)),
            ).lastrowid
            for chunk, vector in zip(chunks, vectors, strict=True):
                chunk_id = db.execute(
                    "INSERT INTO chunks (document_id, ordinal, heading, text, embedding) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (
                        document_id,
                        chunk.ordinal,
                        chunk.heading,
                        chunk.text,
                        np.asarray(vector, dtype=np.float32).tobytes(),
                    ),
                ).lastrowid
                db.execute(
                    "INSERT INTO chunks_fts (rowid, body) VALUES (?, ?)",
                    (chunk_id, chunk.indexed_text),
                )
            self._bump(db)

    def delete_document(self, source: str) -> bool:
        with self.transaction() as db:
            deleted = db.execute("DELETE FROM documents WHERE source = ?", (source,)).rowcount
            if deleted:
                self._bump(db)
        return bool(deleted)

    def reset(self) -> None:
        with self.transaction() as db:
            db.execute("DELETE FROM documents")
            db.execute("DELETE FROM meta WHERE key = 'embedder'")
            self._bump(db)

    def documents(self) -> list[dict]:
        rows = self._query(
            "SELECT d.source, d.title, d.updated_at, COUNT(c.id) AS chunks "
            "FROM documents d LEFT JOIN chunks c ON c.document_id = d.id "
            "GROUP BY d.id ORDER BY d.source"
        )
        return [dict(row) for row in rows]

    def get_chunks(self, ids: Iterable[int]) -> dict[int, Chunk]:
        ids = list(ids)
        if not ids:
            return {}
        marks = ",".join("?" * len(ids))
        rows = self._query(f"{_SELECT} WHERE c.id IN ({marks})", ids)
        return {row["id"]: _chunk(row) for row in rows}

    def neighbours(self, chunk: Chunk, window: int) -> list[Chunk]:
        """Chunks around ``chunk`` in the same section, in reading order."""
        rows = self._query(
            f"{_SELECT} WHERE c.document_id = ? AND c.heading = ? "
            "AND c.ordinal BETWEEN ? AND ? ORDER BY c.ordinal",
            (chunk.document_id, chunk.heading, chunk.ordinal - window, chunk.ordinal + window),
        )
        return [_chunk(row) for row in rows]

    def _vectors(self) -> tuple[np.ndarray, np.ndarray]:
        with self._lock:
            version = self.version
            if self._matrix is None or self._matrix[0] != version:
                rows = self._query("SELECT id, embedding FROM chunks ORDER BY id")
                ids = np.array([r["id"] for r in rows], dtype=np.int64)
                matrix = (
                    np.stack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
                    if rows
                    else np.empty((0, 0), dtype=np.float32)
                )
                self._matrix = (version, ids, matrix)
            return self._matrix[1], self._matrix[2]

    def vectors_for(self, ids: Sequence[int]) -> np.ndarray:
        all_ids, matrix = self._vectors()
        return matrix[np.searchsorted(all_ids, ids)]

    def search_dense(self, vector: np.ndarray, k: int) -> list[tuple[int, float]]:
        ids, matrix = self._vectors()
        if not len(ids):
            return []
        scores = matrix @ vector
        best = np.argsort(-scores, kind="stable")[:k]
        return [(int(ids[i]), float(scores[i])) for i in best]

    def search_keyword(self, query: str, k: int) -> list[tuple[int, float]]:
        terms = list(dict.fromkeys(content_words(query)))
        if not terms:
            return []
        # Terms are alphanumeric only and quoted, so user input cannot inject FTS syntax.
        match = " OR ".join(f'"{t}"' for t in terms)
        rows = self._query(
            "SELECT rowid, bm25(chunks_fts) AS rank FROM chunks_fts "
            "WHERE chunks_fts MATCH ? ORDER BY rank LIMIT ?",
            (match, k),
        )
        return [(row["rowid"], -row["rank"]) for row in rows]
