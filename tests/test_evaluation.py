from pathlib import Path

import pytest

from rag_recall.evaluation.metrics import ndcg_at_k, recall_at_k, reciprocal_rank
from rag_recall.evaluation.runner import (
    _contains,
    evaluate_answers,
    evaluate_retrieval,
    load_cases,
)
from rag_recall.service import RagService
from tests.test_service import offline_settings

DATA = Path(__file__).parent.parent / "data"


def test_metrics():
    ranked, relevant = ["a", "a", "b"], {"b"}
    assert recall_at_k(ranked, relevant, 1) == 0
    assert recall_at_k(ranked, relevant, 2) == 1
    assert reciprocal_rank(ranked, relevant) == 0.5
    assert 0 < ndcg_at_k(ranked, relevant, 5) < 1
    assert ndcg_at_k(["b"], relevant, 5) == 1


def test_expected_text_matches_on_word_start():
    assert _contains("It is quarantined.", "quarantine")
    assert not _contains("Another thing", "no")


def test_bad_case_file(tmp_path):
    (tmp_path / "c.jsonl").write_text('{"question": 1}\n')
    with pytest.raises(ValueError, match="c.jsonl:1"):
        load_cases(tmp_path / "c.jsonl")


def test_every_label_points_at_a_real_section(tmp_path):
    service = RagService.create(offline_settings(tmp_path))
    service.indexer.add_path(DATA / "corpus")
    keys = {f"{c.source}#{c.heading}" for c in service.store.get_chunks(range(1, 500)).values()}
    for case in load_cases(DATA / "eval" / "golden.jsonl"):
        assert case.relevant <= keys, case.question


def test_offline_quality_gate(tmp_path):
    """Regression floor using the model-free backends, so it runs anywhere."""
    service = RagService.create(offline_settings(tmp_path))
    service.indexer.add_path(DATA / "corpus")
    cases = load_cases(DATA / "eval" / "golden.jsonl")
    best = evaluate_retrieval(service, cases)[-1]
    assert best["config"] == "hybrid+rerank"
    assert best["recall@5"] >= 0.8 and best["mrr"] >= 0.65
    report = evaluate_answers(service, cases)
    assert report["answer_accuracy"] >= 0.45
