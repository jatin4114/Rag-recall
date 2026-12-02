# Rag-recall

Ask questions about your own documents and get answers with citations. Runs fully on your
machine by default (ONNX embeddings and reranker, Ollama for generation), and can point at
any OpenAI-compatible API instead.

## Features

- **Ingestion** of Markdown, text, HTML and PDF, with heading-aware chunking and incremental
  re-indexing by content hash
- **Hybrid retrieval**: vector search and BM25 (SQLite FTS5) combined with reciprocal rank fusion
- **Cross-encoder reranking**, MMR diversification and neighbour expansion under a token budget
- **Grounded answers** with numbered citations, a groundedness score and abstention when the
  documents do not contain the answer
- **Conversation memory** that rewrites follow-ups into standalone questions
- **Semantic cache**, cleared automatically when the index changes
- **Interfaces**: CLI, REST API with server-sent events, and a small web chat
- **Evaluation**: labelled question set, retrieval ablation and a CI quality gate
- **Operations**: API key, rate limiting, Prometheus metrics, Docker and GitHub Actions

## Quick start

Requires Python 3.11+ and, for generated answers, [Ollama](https://ollama.com).

```powershell
python -m venv .venv
```

```powershell
.venv\Scripts\Activate.ps1
```

```powershell
pip install -e ".[local,dev]"
```

```powershell
ollama pull qwen2.5:3b
```

```powershell
rag-recall ingest data/corpus
```

```powershell
rag-recall ask "How often are production API keys rotated?"
```

```powershell
rag-recall serve
```

Then open <http://127.0.0.1:8000>. The first run downloads the embedding and reranking models
into `.models/`.

No Ollama and no downloads? Set `RAG_LLM=extractive`, `RAG_EMBEDDER=hashing` and
`RAG_RERANKER=lexical`. Answers then quote source sentences instead of being generated.

## CLI

| Command | Purpose |
|---|---|
| `rag-recall ingest PATH [--prune]` | Index a file or folder |
| `rag-recall ask "..." [--session ID] [--json]` | Answer one question |
| `rag-recall chat` | Interactive conversation |
| `rag-recall list` / `delete SOURCE` / `reset` | Manage the index |
| `rag-recall eval [--answers]` | Evaluate on the labelled set |
| `rag-recall serve [--host] [--port]` | API and web UI |

## HTTP API

| Method and path | Purpose |
|---|---|
| `POST /v1/query` | `{"question": "...", "session_id": "optional"}` |
| `POST /v1/query/stream` | Same, as server-sent events: `sources`, `token`, `done` or `error` |
| `GET /v1/documents`, `POST /v1/documents` | List, or upload a file (multipart field `file`) |
| `DELETE /v1/documents/{source}` | Remove a document |
| `DELETE /v1/sessions/{id}` | Forget a conversation |
| `GET /healthz`, `/readyz`, `/metrics` | Operations (unauthenticated) |

Interactive API docs are at `/docs`. With `RAG_API_KEY` set, `/v1` requests need an
`X-API-Key` header. Without a key the server only accepts loopback host names, and
`serve` refuses to listen on other addresses.

## Configuration

All settings are environment variables prefixed `RAG_`; see [.env.example](.env.example) and
[config.py](src/rag_recall/config.py).

## Evaluation

38 questions (32 answerable, 6 not) over the sample corpus, with `BAAI/bge-small-en-v1.5`,
`ms-marco-MiniLM-L-6-v2` and `qwen2.5:3b` on an RTX 3060 laptop:

| Retrieval | recall@1 | recall@5 | MRR | nDCG@5 |
|---|---|---|---|---|
| keyword | 0.875 | 0.969 | 0.917 | 0.930 |
| dense | 0.906 | 0.969 | 0.938 | 0.946 |
| hybrid | 0.938 | 0.969 | 0.953 | 0.957 |
| hybrid + rerank | 1.000 | 1.000 | 1.000 | 1.000 |

Answers: 0.969 contain the expected fact, 0.969 cite the right section, 1.000 of
unanswerable questions are refused, mean lexical groundedness 0.823.

Read these as a regression baseline, not a benchmark: the corpus is small and synthetic, and
the abstention thresholds were tuned on this same set. Details in
[docs/evaluation.md](docs/evaluation.md).

## Docker

```powershell
$env:RAG_API_KEY = "choose-a-long-random-value"
```

```powershell
docker compose up --build -d
```

```powershell
docker compose exec ollama ollama pull qwen2.5:3b
```

## Development

```powershell
pytest
```

```powershell
ruff check .
```

```powershell
mypy src
```

Design notes are in [docs/architecture.md](docs/architecture.md). All sample data describes a
fictional company.

## License

[MIT](LICENSE)
