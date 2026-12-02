"""Run a labelled question set against retrieval configurations and, optionally, the LLM."""

import json
import re
import statistics
import time
from dataclasses import dataclass, replace
from pathlib import Path

from rag_recall.evaluation.metrics import ndcg_at_k, recall_at_k, reciprocal_rank
from rag_recall.retrieval.retriever import Mode, Retriever
from rag_recall.service import RagService


@dataclass(frozen=True)
class Case:
    question: str
    relevant: frozenset[str]
    expect: tuple[str, ...]

    @property
    def answerable(self) -> bool:
        return bool(self.relevant)


def load_cases(path: Path) -> list[Case]:
    cases = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            cases.append(Case(row["question"], frozenset(row["relevant"]), tuple(row["expect"])))
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            raise ValueError(f"{path}:{number}: invalid evaluation case ({exc})") from exc
    if not cases:
        raise ValueError(f"{path} has no cases")
    return cases


def _mean(values: list[float]) -> float:
    return round(statistics.fmean(values), 3) if values else 0.0


CONFIGS: list[tuple[str, Mode, bool]] = [
    ("keyword", "keyword", False),
    ("dense", "dense", False),
    ("hybrid", "hybrid", False),
    ("hybrid+rerank", "hybrid", True),
]


def evaluate_retrieval(service: RagService, cases: list[Case]) -> list[dict]:
    """Compare retrieval configurations on the answerable cases."""
    base = service.retriever
    answerable = [c for c in cases if c.answerable]
    rows = []
    for name, mode, rerank in CONFIGS:
        if rerank and base.reranker is None:
            continue
        retriever = Retriever(
            base.store,
            base.embedder,
            base.reranker if rerank else None,
            replace(base.options, mode=mode),
        )
        hit1, recall, mrr, ndcg, latency = [], [], [], [], []
        for case in answerable:
            started = time.perf_counter()
            results = retriever.search(case.question)
            latency.append((time.perf_counter() - started) * 1000)
            ranked = [f"{r.chunk.source}#{r.chunk.heading}" for r in results]
            relevant = set(case.relevant)
            hit1.append(recall_at_k(ranked, relevant, 1))
            recall.append(recall_at_k(ranked, relevant, base.options.top_k))
            mrr.append(reciprocal_rank(ranked, relevant))
            ndcg.append(ndcg_at_k(ranked, relevant, base.options.top_k))
        rows.append(
            {
                "config": name,
                "recall@1": _mean(hit1),
                f"recall@{base.options.top_k}": _mean(recall),
                "mrr": _mean(mrr),
                f"ndcg@{base.options.top_k}": _mean(ndcg),
                "p50_ms": round(statistics.median(latency), 1),
            }
        )
    return rows


def _contains(text: str, expected: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(expected.lower())}", text.lower()) is not None


def evaluate_answers(service: RagService, cases: list[Case]) -> dict:
    """End-to-end quality: expected facts, citations, groundedness and abstention."""
    correct, cited, grounded, refused, latency = [], [], [], [], []
    failures = []
    cache, service.cache = service.cache, None
    try:
        for case in cases:
            answer = service.ask(case.question)
            latency.append(answer.timings_ms["total"])
            if not case.answerable:
                ok = answer.abstained
                refused.append(float(ok))
            else:
                ok = not answer.abstained and any(_contains(answer.text, e) for e in case.expect)
                correct.append(float(ok))
                keys = {
                    f"{s.source}#{s.heading}" for s in answer.sources if s.number in answer.cited
                }
                cited.append(float(bool(keys & case.relevant)))
                if not answer.abstained:
                    grounded.append(answer.groundedness)
            if not ok:
                failures.append({"question": case.question, "answer": answer.text})
    finally:
        service.cache = cache
    return {
        "llm": service.llm.name,
        "cases": len(cases),
        "answer_accuracy": _mean(correct),
        "citation_hit_rate": _mean(cited),
        "groundedness": _mean(grounded),
        "abstention_accuracy": _mean(refused),
        "p50_ms": round(statistics.median(latency), 1),
        "failures": failures,
    }


def markdown_table(rows: list[dict]) -> str:
    headers = list(rows[0])
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(str(row[h]) for h in headers) + " |" for row in rows]
    return "\n".join(lines)
