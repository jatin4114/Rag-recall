import numpy as np
import pytest

from rag_recall.models import Document
from rag_recall.retrieval.fusion import mmr, reciprocal_rank_fusion
from rag_recall.retrieval.rerank import LexicalReranker
from rag_recall.retrieval.retriever import RetrievalOptions, Retriever, _stitch
from rag_recall.store import Store
from tests.conftest import index


def test_rrf_rewards_agreement():
    assert list(reciprocal_rank_fusion([[1, 2, 3], [2, 4]]))[0] == 2


def test_mmr_prefers_a_different_second_result():
    vectors = np.array([[1, 0], [1, 0], [0, 1]], dtype=np.float32)
    assert mmr(np.array([0.9, 0.89, 0.5]), vectors, k=2, lam=0.5) == [0, 2]
    assert mmr(np.array([]), vectors, k=2) == []


@pytest.mark.parametrize("mode", ["hybrid", "dense", "keyword"])
@pytest.mark.parametrize("reranker", [None, LexicalReranker()])
def test_every_mode_finds_parental_leave(store, embedder, mode, reranker):
    retriever = Retriever(store, embedder, reranker, RetrievalOptions(mode=mode, top_k=2))
    assert retriever.search("paid parental leave weeks")[0].chunk.heading == "Parental leave"


def test_empty_index_returns_nothing(embedder):
    assert Retriever(Store(":memory:"), embedder).search("anything") == []


def test_assemble_expands_neighbours_within_budget(embedder):
    store = Store(":memory:")
    body = " ".join(f"Fact {i} concerns the zebra programme." for i in range(80))
    index(store, embedder, [Document(source="z.md", title="Z", text=body)])
    retriever = Retriever(store, embedder, options=RetrievalOptions(top_k=3))
    results = retriever.search("zebra programme fact")
    passages = retriever.assemble(results, budget=2000, window=1)
    assert len(passages[0].text) > len(results[0].chunk.text)
    assert [p.number for p in passages] == list(range(1, len(passages) + 1))
    assert len(retriever.assemble(results, budget=1, window=1)) == 1


def test_stitch_removes_overlap():
    shared = "the overlapping sentence here."
    assert _stitch([f"Start. {shared}", f"{shared} End."]) == f"Start. {shared} End."
