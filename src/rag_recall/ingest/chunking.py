"""Structure-aware chunking.

Text is first split on headings so a chunk never straddles two sections. Within a
section, sentences are packed up to the token budget, with a sentence-level overlap
between neighbouring chunks so facts on a boundary stay retrievable.
"""

import re
from collections.abc import Iterator

from rag_recall.models import Chunk, Document
from rag_recall.text import estimate_tokens, sentences

_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*$")


def sections(text: str) -> Iterator[tuple[str, str]]:
    """Yield ``(heading_path, body)`` pairs. The level-1 title is left out of the path."""
    stack: list[tuple[int, str]] = []
    body: list[str] = []
    path = ""
    fenced = False
    for line in text.split("\n"):
        if line.startswith("```"):
            fenced = not fenced
        match = None if fenced else _HEADING.match(line)
        if not match:
            body.append(line)
            continue
        if "".join(body).strip():
            yield path, "\n".join(body).strip()
        body = []
        level = len(match.group(1))
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, match.group(2)))
        path = " > ".join(name for lvl, name in stack if lvl > 1)
    if "".join(body).strip():
        yield path, "\n".join(body).strip()


def _units(body: str, budget: int) -> Iterator[tuple[str, str]]:
    """Yield ``(separator, unit)``; units larger than the budget are split by words."""
    for paragraph in re.split(r"\n{2,}", body):
        lines = paragraph.split("\n")
        is_block = any(re.match(r"\s*([-*|]|\d+\.|```)", line) for line in lines)
        pieces = lines if is_block else sentences(paragraph.replace("\n", " "))
        separator = "\n\n"
        for piece in pieces:
            if estimate_tokens(piece) <= budget:
                yield separator, piece
            else:
                current: list[str] = []
                for word in piece.split():
                    if current and estimate_tokens(" ".join([*current, word])) > budget:
                        yield separator, " ".join(current)
                        current, separator = [], " "
                    current.append(word[: budget * 4])
                if current:
                    yield separator, " ".join(current)
            separator = "\n" if is_block else " "


def _join(units: list[tuple[str, str]]) -> str:
    return "".join((sep if i else "") + unit for i, (sep, unit) in enumerate(units)).strip()


def _pack(body: str, budget: int, overlap: int) -> Iterator[str]:
    window: list[tuple[str, str]] = []
    fresh = False
    for unit in _units(body, budget):
        if fresh and estimate_tokens(_join([*window, unit])) > budget:
            yield _join(window)
            tail: list[tuple[str, str]] = []
            for previous in reversed(window):
                if estimate_tokens(_join([previous, *tail])) > overlap:
                    break
                tail.insert(0, previous)
            window, fresh = tail, False
            while window and estimate_tokens(_join([*window, unit])) > budget:
                window.pop(0)
        window.append(unit)
        fresh = True
    if fresh:
        yield _join(window)


def chunk_document(document: Document, chunk_tokens: int = 220, overlap: int = 40) -> list[Chunk]:
    if overlap >= chunk_tokens:
        raise ValueError("chunk overlap must be smaller than chunk size")
    chunks: list[Chunk] = []
    for heading, body in sections(document.text):
        for text in _pack(body, chunk_tokens, overlap):
            chunks.append(
                Chunk(
                    text=text,
                    ordinal=len(chunks),
                    heading=heading,
                    source=document.source,
                    title=document.title,
                )
            )
    return chunks
