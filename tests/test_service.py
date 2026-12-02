import pytest

from rag_recall.config import Settings
from rag_recall.generation.prompts import ABSTAIN
from rag_recall.service import RagService
from tests.conftest import DOCS


def offline_settings(tmp_path, **overrides):
    values = dict(
        data_dir=tmp_path,
        embedder="hashing",
        reranker="lexical",
        llm="extractive",
        min_relevance=0.3,
    )
    return Settings(_env_file=None, **{**values, **overrides})


@pytest.fixture
def service(tmp_path):
    service = RagService.create(offline_settings(tmp_path))
    for document in DOCS:
        service.indexer.add(document)
    yield service
    service.close()


def test_answer_is_cited_and_grounded(service):
    answer = service.ask("How many weeks of parental leave do primary caregivers receive?")
    assert "26 weeks" in answer.text
    assert 1 in answer.cited and answer.invalid_citations == []
    assert answer.groundedness == 1.0
    assert answer.sources[0].source == "leave.md"


def test_off_topic_question_abstains(service):
    answer = service.ask("What is the boiling point of tungsten?")
    assert answer.abstained and answer.text == ABSTAIN and answer.sources == []


def test_a_similar_embedding_overrides_a_low_reranker_score(service):
    question = "How many weeks of parental leave?"
    service.settings.min_relevance = 1.0
    service.settings.min_similarity = 1.0
    assert service.retrieve(question) == []
    service.settings.min_similarity = 0.1
    assert service.retrieve(question)


def test_irrelevant_hits_are_left_out_of_the_context(service):
    passages = service.retrieve("How many weeks of paid parental leave?")
    assert passages and "security.md" not in {p.chunk.source for p in passages}


def test_cache_hit_then_invalidated_by_ingest(service):
    question = "How often should keys be rotated?"
    assert not service.ask(question).cached
    assert service.ask(question).cached
    service.store.delete_document("leave.md")
    assert not service.ask(question).cached


def test_follow_up_uses_session_history(service):
    service.ask("What is the parental leave policy?", session_id="s")
    follow = service.ask("How many weeks is it?", session_id="s")
    assert "parental leave" in follow.standalone_question.lower()
    assert "26 weeks" in follow.text


def test_stream_event_order(service):
    kinds = [e["type"] for e in service.ask_stream("annual leave days")]
    assert kinds[0] == "sources" and kinds[-1] == "done" and "token" in kinds
