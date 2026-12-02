import numpy as np

from rag_recall.cache import SemanticCache

V = np.array([1.0, 0.0], dtype=np.float32)
OTHER = np.array([0.0, 1.0], dtype=np.float32)


def test_hit_miss_and_invalidation():
    cache = SemanticCache(threshold=0.9)
    cache.put("leave days", V, 1, "answer")
    assert cache.get("days of leave", V, 1) == "answer"
    assert cache.get("passwords", OTHER, 1) is None
    assert cache.get("leave days", V, 2) is None


def test_different_numbers_never_share_an_answer():
    cache = SemanticCache(threshold=0.9)
    cache.put("revenue 2025", V, 1, "old")
    assert cache.get("revenue 2026", V, 1) is None


def test_capacity_evicts_least_recently_used():
    cache = SemanticCache(threshold=0.99, capacity=1)
    cache.put("a", V, 1, "a")
    cache.put("b", OTHER, 1, "b")
    assert cache.get("a", V, 1) is None and cache.get("b", OTHER, 1) == "b"
