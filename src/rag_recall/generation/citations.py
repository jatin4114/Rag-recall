"""Checking what an answer claims against the sources it cites."""

import re
from collections.abc import Sequence
from dataclasses import dataclass

from rag_recall.retrieval.retriever import Passage
from rag_recall.text import content_words, sentences

_MARKER = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


@dataclass(frozen=True)
class CitationReport:
    cited: list[int]
    invalid: list[int]
    # Share of answer sentences whose wording is supported by the retrieved sources.
    groundedness: float


def parse_citations(text: str) -> list[int]:
    numbers = [int(n) for group in _MARKER.findall(text) for n in group.split(",")]
    return list(dict.fromkeys(numbers))


def check_citations(
    answer: str, passages: Sequence[Passage], threshold: float = 0.6
) -> CitationReport:
    """Lexical support check: a cheap hallucination signal, not an entailment proof."""
    available = {p.number: set(content_words(f"{p.chunk.indexed_text} {p.text}")) for p in passages}
    numbers = parse_citations(answer)
    cited = [n for n in numbers if n in available]
    invalid = [n for n in numbers if n not in available]

    everything = set().union(*available.values()) if available else set()
    supported = total = 0
    # Markers written after the full stop belong to the sentence before them.
    normalised = re.sub(r"([.!?])((?:\s*\[[\d, ]+\])+)", r"\2\1", answer)
    for sentence in sentences(normalised):
        terms = set(content_words(_MARKER.sub("", sentence)))
        if not terms:
            continue
        local = [available[n] for n in parse_citations(sentence) if n in available]
        pool = set().union(*local) if local else everything
        total += 1
        supported += len(terms & pool) / len(terms) >= threshold
    return CitationReport(cited, invalid, supported / total if total else 0.0)
