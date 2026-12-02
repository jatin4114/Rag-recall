import pytest

from rag_recall.ingest.chunking import chunk_document, sections
from rag_recall.models import Document
from rag_recall.text import estimate_tokens


def doc(text):
    return Document(source="s.md", title="T", text=text)


def test_sections_build_heading_paths_and_ignore_code_fences():
    text = "# T\nintro\n## A\n### B\nbody\n```\n# not a heading\n```\n## C\nend"
    assert [path for path, _ in sections(text)] == ["", "A > B", "C"]


def test_chunks_respect_budget_and_overlap():
    body = " ".join(f"Sentence number {i} talks about topic {i}." for i in range(60))
    chunks = chunk_document(doc(body), chunk_tokens=60, overlap=20)
    assert len(chunks) > 3
    assert all(estimate_tokens(c.text) <= 60 for c in chunks)
    assert [c.ordinal for c in chunks] == list(range(len(chunks)))
    last_sentence = chunks[0].text.rsplit(". ", 1)[-1]
    assert last_sentence in chunks[1].text


def test_oversized_sentence_is_split_without_losing_words():
    body = " ".join(f"w{i}" for i in range(500))
    chunks = chunk_document(doc(body), chunk_tokens=50, overlap=0)
    assert " ".join(c.text for c in chunks).split() == body.split()


def test_list_items_stay_on_separate_lines():
    assert "- one\n- two" in chunk_document(doc("- one\n- two"))[0].text


def test_overlap_must_be_smaller_than_chunk():
    with pytest.raises(ValueError):
        chunk_document(doc("x"), chunk_tokens=40, overlap=40)
