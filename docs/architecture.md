# Architecture

```mermaid
flowchart LR
  subgraph Ingest
    F[files] --> L[loaders] --> C[chunker] --> E1[embedder] --> DB[(SQLite: chunks, vectors, FTS5)]
  end
  subgraph Query
    Q[question] --> M[condense with history] --> K{cache hit?}
    K -- no --> H[dense + BM25] --> R[RRF] --> X[rerank] --> D[MMR] --> G[gate and assemble]
    G --> P[prompt] --> LLM --> V[citation check] --> A[answer]
    K -- yes --> A
  end
  DB --> H
```

## Modules

| Module | Responsibility |
|---|---|
| `ingest/` | Load, clean, chunk and incrementally index |
| `embeddings` | `fastembed` model or hermetic hashing embedder |
| `store` | SQLite persistence, keyword and vector search |
| `retrieval/` | Fusion, reranking, diversification, context assembly |
| `generation/` | Model backends, prompts, citation checks |
| `memory`, `cache` | Sessions, follow-up rewriting, semantic cache |
| `service` | The one pipeline used by CLI, API and evaluation |

## Decisions

**SQLite for everything.** One file, transactional updates across text, vectors and the
keyword index, nothing to operate. Vector search is an exact scan, which stops being
reasonable somewhere in the hundreds of thousands of chunks; `Store` is the seam for an
approximate index or a vector database.

**Rank fusion instead of score mixing.** BM25 and cosine scores are on unrelated scales.
Reciprocal rank fusion needs only the ordering.

**Two-signal relevance gate.** A hit enters the context if the cross-encoder scores it above
`RAG_MIN_RELEVANCE` *or* its embedding similarity is above `RAG_MIN_SIMILARITY`. The reranker
alone gave near-zero scores to some correct paraphrase matches. If nothing passes, the model
is not called. Both thresholds depend on the chosen models and should be re-tuned with them.

**Headings are indexed with chunk text**, so a chunk that says only "26 weeks" can still be
found by "parental leave".

## Security model

- Document text is untrusted. It is delimited as sources, cannot close its own block, and the
  system prompt says not to follow it. This reduces prompt injection risk but cannot remove it;
  the model has no tools, so the impact is limited to the answer text.
- Keyword queries are rebuilt from alphanumeric terms, so FTS syntax cannot be injected.
- The web UI inserts model and document text with `textContent` under a strict CSP.
- Cross-origin browser requests are refused. Without an API key, only loopback host names are
  served, which blocks DNS rebinding.
- One API key grants everything, including upload and delete. Sessions are not tied to users.

## Limitations

- Groundedness is word overlap. It flags unsupported sentences but cannot detect a negation or
  a swapped number among otherwise matching words.
- The rate limiter and cache are per process.
- Scanned PDFs need OCR before ingestion.
- Models and the embedding index are English-oriented.
