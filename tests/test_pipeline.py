import pytest

from rag_recall.ingest.pipeline import Indexer
from rag_recall.store import Store


@pytest.fixture
def indexer(embedder):
    return Indexer(Store(":memory:"), embedder)


def test_reingest_is_incremental(indexer, tmp_path):
    (tmp_path / "a.md").write_text("# A\nfirst version")
    (tmp_path / "b.md").write_text("# B\nstays")
    assert indexer.add_path(tmp_path).added == ["a.md", "b.md"]

    (tmp_path / "a.md").write_text("# A\nsecond version")
    report = indexer.add_path(tmp_path)
    assert (report.updated, report.skipped) == (["a.md"], ["b.md"])

    (tmp_path / "b.md").unlink()
    assert indexer.add_path(tmp_path, prune=True).removed == ["b.md"]
    assert [d["source"] for d in indexer.store.documents()] == ["a.md"]


def test_bad_files_are_reported_not_fatal(indexer, tmp_path):
    (tmp_path / "broken.pdf").write_bytes(b"not a pdf")
    (tmp_path / "empty.txt").write_text("   ")
    (tmp_path / "ok.txt").write_text("fine")
    report = indexer.add_path(tmp_path)
    assert report.added == ["ok.txt"]
    assert set(report.failed) == {"broken.pdf", "empty.txt"}


def test_changing_chunk_settings_reindexes(indexer, tmp_path):
    (tmp_path / "a.md").write_text("# A\ntext")
    indexer.add_path(tmp_path)
    indexer.chunk_tokens = 100
    assert indexer.add_path(tmp_path).updated == ["a.md"]


def test_prune_needs_a_directory(indexer, tmp_path):
    file = tmp_path / "a.md"
    file.write_text("x")
    with pytest.raises(ValueError):
        indexer.add_path(file, prune=True)
