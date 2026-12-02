"""Semantic answer cache, keyed on query meaning and invalidated by index changes."""

import re
import threading
from collections import OrderedDict
from typing import Any

import numpy as np

_NUMBER = re.compile(r"\d+")


class SemanticCache:
    def __init__(self, threshold: float = 0.97, capacity: int = 256) -> None:
        self.threshold = threshold
        self.capacity = capacity
        self._entries: OrderedDict[str, tuple[np.ndarray, Any]] = OrderedDict()
        self._version: int | None = None
        self._lock = threading.Lock()

    def _sync(self, version: int) -> None:
        if version != self._version:
            self._entries.clear()
            self._version = version

    def get(self, query: str, vector: np.ndarray, version: int) -> Any | None:
        numbers = _NUMBER.findall(query)
        with self._lock:
            self._sync(version)
            best_key, best = None, self.threshold
            for key, (stored, _) in self._entries.items():
                # "Q1 2025" and "Q1 2026" embed almost identically but are different questions.
                if _NUMBER.findall(key) != numbers:
                    continue
                score = 1.0 if key == query else float(stored @ vector)
                if score >= best:
                    best_key, best = key, score
            if best_key is None:
                return None
            self._entries.move_to_end(best_key)
            return self._entries[best_key][1]

    def put(self, query: str, vector: np.ndarray, version: int, value: Any) -> None:
        with self._lock:
            self._sync(version)
            self._entries[query] = (vector, value)
            self._entries.move_to_end(query)
            while len(self._entries) > self.capacity:
                self._entries.popitem(last=False)
