import pytest

from rag_recall.embeddings import HashingEmbedder
from rag_recall.ingest.chunking import chunk_document
from rag_recall.models import Document
from rag_recall.store import Store, content_hash

DOCS = [
    Document(
        source="leave.md",
        title="Leave Policy",
        text="# Leave Policy\n## Annual leave\nEmployees receive 24 days of paid annual leave."
        "\n## Parental leave\nPrimary caregivers receive 26 weeks of paid parental leave.",
    ),
    Document(
        source="security.md",
        title="Security",
        text="# Security\n## Passwords\nUse a password manager. Rotate keys every 90 days.",
    ),
]


def index(store: Store, embedder, documents=DOCS) -> None:
    store.ensure_embedder(embedder.name)
    for document in documents:
        chunks = chunk_document(document)
        vectors = embedder.embed_documents([c.indexed_text for c in chunks])
        store.upsert_document(document, content_hash(document), chunks, vectors)


@pytest.fixture
def embedder():
    return HashingEmbedder()


@pytest.fixture
def store(embedder):
    store = Store(":memory:")
    index(store, embedder)
    yield store
    store.close()
