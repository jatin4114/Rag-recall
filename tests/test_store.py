import pytest

from rag_recall.store import EmbeddingMismatchError


def test_dense_and_keyword_search_find_the_right_section(store, embedder):
    for hits in (
        store.search_dense(embedder.embed_query("parental leave weeks"), 1),
        store.search_keyword("parental leave weeks", 1),
    ):
        assert store.get_chunks([hits[0][0]])[hits[0][0]].heading == "Parental leave"


def test_keyword_search_is_safe_with_fts_syntax(store):
    assert store.search_keyword('") OR NEAR( * : -', 5) == []
    assert store.search_keyword('password" AND (', 5)


def test_delete_removes_chunks_from_both_indexes(store, embedder):
    version = store.version
    assert store.delete_document("security.md")
    assert not store.delete_document("security.md")
    assert store.version == version + 1
    assert store.search_keyword("password", 5) == []
    ids = [i for i, _ in store.search_dense(embedder.embed_query("password"), 10)]
    assert {c.source for c in store.get_chunks(ids).values()} == {"leave.md"}


def test_mixing_embedding_models_is_refused(store):
    with pytest.raises(EmbeddingMismatchError):
        store.ensure_embedder("another-model")
    store.reset()
    store.ensure_embedder("another-model")
