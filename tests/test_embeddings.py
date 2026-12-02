import numpy as np

from rag_recall.embeddings import HashingEmbedder


def test_hashing_embedder_is_deterministic_and_normalised():
    embedder = HashingEmbedder()
    a, b = embedder.embed_documents(["parental leave policy", "parental leave policy"])
    assert np.array_equal(a, b)
    assert np.isclose(np.linalg.norm(a), 1.0)


def test_related_text_scores_higher_than_unrelated():
    embedder = HashingEmbedder()
    docs = embedder.embed_documents(["annual leave days", "kubernetes pod networking"])
    scores = docs @ embedder.embed_query("how many leave days per year")
    assert scores[0] > scores[1]


def test_empty_input():
    embedder = HashingEmbedder()
    assert embedder.embed_documents([]).shape == (0, 384)
    assert np.linalg.norm(embedder.embed_query("")) == 0
