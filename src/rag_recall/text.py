"""Small text utilities used by chunking, retrieval and evaluation."""

import re

_WORD = re.compile(r"[a-z0-9]+")
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])|\n{2,}")

STOPWORDS = frozenset(
    "a an and any are as at be but by can do does for from has have how i if in is it its "
    "may me my of on or our should so than that the their them then there these they this to "
    "was we what when where which who why will with you your".split()
)


def words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def content_words(text: str) -> list[str]:
    return [w for w in words(text) if w not in STOPWORDS]


def sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE.split(text) if s.strip()]


def estimate_tokens(text: str) -> int:
    """Cheap tokenizer-free estimate (about 4 characters per token for English)."""
    return (len(text) + 3) // 4
