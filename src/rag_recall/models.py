"""Core domain objects shared across the pipeline."""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Document:
    source: str
    title: str
    text: str
    metadata: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Chunk:
    text: str
    ordinal: int
    heading: str = ""
    id: int | None = None
    document_id: int | None = None
    source: str = ""
    title: str = ""

    @property
    def indexed_text(self) -> str:
        """Text as seen by the embedder and keyword index: heading context first."""
        parts = [self.title] if self.title else []
        if self.heading and self.heading != self.title:
            parts.append(self.heading)
        return f"{' > '.join(parts)}\n{self.text}" if parts else self.text


@dataclass(frozen=True)
class ScoredChunk:
    chunk: Chunk
    score: float
    signals: dict[str, float] = field(default_factory=dict)
