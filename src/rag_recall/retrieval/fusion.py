"""Reciprocal rank fusion and maximal marginal relevance."""

from collections.abc import Sequence

import numpy as np


def reciprocal_rank_fusion(rankings: Sequence[Sequence[int]], k: int = 60) -> dict[int, float]:
    """Combine ranked id lists. Uses ranks only, so incompatible score scales are fine."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return dict(sorted(scores.items(), key=lambda pair: -pair[1]))


def mmr(relevance: np.ndarray, vectors: np.ndarray, k: int, lam: float = 0.75) -> list[int]:
    """Pick up to ``k`` indices balancing relevance against similarity to earlier picks."""
    if not len(relevance):
        return []
    spread = relevance.max() - relevance.min()
    scaled = (relevance - relevance.min()) / spread if spread > 0 else np.ones_like(relevance)
    similarity = vectors @ vectors.T
    chosen = [int(np.argmax(scaled))]
    while len(chosen) < min(k, len(scaled)):
        redundancy = similarity[:, chosen].max(axis=1)
        gain = lam * scaled - (1 - lam) * redundancy
        gain[chosen] = -np.inf
        chosen.append(int(np.argmax(gain)))
    return chosen
