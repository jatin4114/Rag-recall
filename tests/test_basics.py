from rag_recall.config import Settings
from rag_recall.models import Chunk
from rag_recall.text import content_words, estimate_tokens, sentences


def test_settings_read_environment(monkeypatch):
    monkeypatch.setenv("RAG_TOP_K", "9")
    assert Settings(_env_file=None).top_k == 9


def test_indexed_text_includes_heading_context():
    chunk = Chunk(text="body", ordinal=0, heading="Leave", title="Handbook")
    assert chunk.indexed_text == "Handbook > Leave\nbody"


def test_text_helpers():
    assert content_words("What is the leave policy?") == ["leave", "policy"]
    assert sentences("One. Two!\n\nthree") == ["One.", "Two!", "three"]
    assert estimate_tokens("") == 0 and estimate_tokens("abcd") == 1
