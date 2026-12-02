"""Prometheus metrics, one registry per application instance."""

from prometheus_client import CollectorRegistry, Counter, Histogram


class Metrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.queries = Counter(
            "rag_queries_total", "Questions processed", ["outcome"], registry=self.registry
        )
        self.latency = Histogram(
            "rag_query_stage_seconds",
            "Time spent per query stage",
            ["stage"],
            buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60),
            registry=self.registry,
        )
        self.documents = Counter(
            "rag_documents_ingested_total", "Documents indexed", registry=self.registry
        )

    def observe(self, answer: dict) -> None:
        if answer["cached"]:
            outcome = "cached"
        elif answer["abstained"]:
            outcome = "abstained"
        else:
            outcome = "answered"
        self.queries.labels(outcome).inc()
        for stage, milliseconds in answer["timings_ms"].items():
            self.latency.labels(stage).observe(milliseconds / 1000)
