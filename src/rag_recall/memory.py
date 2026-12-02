"""Conversation memory and follow-up resolution."""

import logging
import sqlite3
import threading
from collections.abc import Sequence
from pathlib import Path

from rag_recall.generation.llm import LLM, LLMError, Message, complete
from rag_recall.generation.prompts import condense_messages
from rag_recall.text import content_words, words

log = logging.getLogger(__name__)

_REFERENCES = frozenset("it its that this those these they them their he she there one".split())


class SessionStore:
    def __init__(self, path: Path | str) -> None:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._lock = threading.RLock()
        with self._lock, self._db:
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS messages ("
                "id INTEGER PRIMARY KEY, session_id TEXT NOT NULL, role TEXT NOT NULL, "
                "content TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)"
            )
            self._db.execute(
                "CREATE INDEX IF NOT EXISTS messages_session ON messages (session_id, id)"
            )

    def add_turn(self, session_id: str, question: str, answer: str) -> None:
        with self._lock, self._db:
            self._db.executemany(
                "INSERT INTO messages (session_id, role, content) VALUES (?, ?, ?)",
                [(session_id, "user", question), (session_id, "assistant", answer)],
            )

    def history(self, session_id: str, turns: int = 4) -> list[Message]:
        with self._lock:
            rows = self._db.execute(
                "SELECT role, content FROM messages WHERE session_id = ? ORDER BY id DESC LIMIT ?",
                (session_id, turns * 2),
            ).fetchall()
        return [{"role": role, "content": content} for role, content in reversed(rows)]

    def clear(self, session_id: str) -> None:
        with self._lock, self._db:
            self._db.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))

    def close(self) -> None:
        self._db.close()


def needs_context(question: str) -> bool:
    """Whether a question probably leans on earlier turns."""
    tokens = words(question)
    return (
        bool(_REFERENCES & set(tokens))
        or len(content_words(question)) <= 2
        or question.lower().startswith(("and ", "what about", "how about"))
    )


def condense(question: str, history: Sequence[Message], llm: LLM) -> str:
    """Rewrite a follow-up into a standalone retrieval query."""
    if not history or not needs_context(question):
        return question
    previous = next((m["content"] for m in reversed(history) if m["role"] == "user"), "")
    fallback = f"{previous} {question}".strip()
    if not getattr(llm, "can_rewrite", True):
        return fallback
    try:
        rewritten = complete(llm, condense_messages(question, history))
    except LLMError as exc:
        log.warning("query rewrite failed: %s", exc)
        return fallback
    lines = rewritten.strip().strip('"').splitlines()
    return lines[0] if lines and len(lines[0]) <= 500 else fallback
