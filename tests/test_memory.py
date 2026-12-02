from rag_recall.generation.llm import ExtractiveLLM, LLMError
from rag_recall.memory import SessionStore, condense, needs_context


class Scripted:
    name = "scripted"

    def __init__(self, reply):
        self.reply = reply

    def stream(self, messages):
        if isinstance(self.reply, Exception):
            raise self.reply
        yield self.reply


HISTORY = [
    {"role": "user", "content": "What is the parental leave policy?"},
    {"role": "assistant", "content": "26 weeks."},
]


def test_sessions_are_isolated_and_windowed():
    sessions = SessionStore(":memory:")
    for i in range(6):
        sessions.add_turn("a", f"q{i}", f"a{i}")
    assert [m["content"] for m in sessions.history("a", turns=2)] == ["q4", "a4", "q5", "a5"]
    assert sessions.history("b") == []
    sessions.clear("a")
    assert sessions.history("a") == []


def test_standalone_questions_are_left_alone():
    question = "How often must encryption keys be rotated?"
    assert not needs_context(question)
    assert condense(question, HISTORY, Scripted("nope")) == question


def test_follow_up_is_rewritten():
    assert condense("Is it paid?", HISTORY, Scripted('"Is parental leave paid?"')) == (
        "Is parental leave paid?"
    )


def test_rewrite_falls_back_without_a_capable_model():
    expected = "What is the parental leave policy? Is it paid?"
    for llm in (ExtractiveLLM(), Scripted(LLMError("down")), Scripted("")):
        assert condense("Is it paid?", HISTORY, llm) == expected
