
# LegalRAG Architecture

LegalRAG is a production-oriented Retrieval-Augmented
Generation prototype for legal document question answering.

## System Architecture

```mermaid
flowchart TD
    U[User] --> UI[Streamlit Frontend]
    UI --> API[FastAPI Backend]
    API --> RL[Rate Limiter]
    RL --> RAG[Advanced RAG Pipeline]

    RL --> Redis[(Redis)]
    RAG --> Redis
    RAG --> Q[(Qdrant)]
    RAG --> O[OpenAI API]
    RAG --> F[Langfuse Observability]
```

## Document Ingestion

```mermaid
flowchart TD
    PDF[Legal PDF] --> D[Docling Parser]
    D --> C[Structure-aware Chunking]

    C --> DE[OpenAI Dense Embeddings]
    C --> SE[FastEmbed BM25 Sparse Embeddings]

    DE --> Q[(Qdrant Hybrid Collection)]
    SE --> Q
    C --> M[Section and Page Metadata]
    M --> Q
```

## Advanced RAG Pipeline

```mermaid
flowchart TD
    U[User Question] --> AC{Answer Cache Hit?}

    AC -->|Yes| OUT[Final Response]
    AC -->|No| RC{Retrieval Cache Hit?}

    RC -->|No| EC{Embedding Cache Hit?}
    EC -->|No| E[Generate Query Embedding]
    EC -->|Yes| H[Hybrid Retrieval]
    E --> H

    H --> D[Dense Search]
    H --> S[BM25 Sparse Search]
    D --> RRF[Reciprocal Rank Fusion]
    S --> RRF

    RRF --> R[ONNX Cross-encoder Reranking]
    R --> F[Relevance Filtering]
    F --> RS[Cache Retrieval Results]

    RC -->|Yes| CHECK{Relevant Context Available?}
    RS --> CHECK

    CHECK -->|No| FB[Insufficient Information]
    CHECK -->|Yes| C[Build Context with Source IDs]

    C --> LLM[Structured LLM Generation]
    LLM --> V{Answerable and Valid Citation IDs?}

    V -->|No| FB
    V -->|Yes| CA[Cache Answer]
    CA --> OUT
    FB --> OUT
```

## Architecture Decisions

| Decision | Rationale |
|---|---|
| Structure-aware chunking | Preserve legal clause boundaries |
| Hybrid retrieval | Combine semantic and keyword matching |
| RRF | Combine dense and sparse search rankings |
| Cross-encoder reranking | Improve candidate relevance |
| Relevance threshold | Reject low-scoring retrieved evidence |
| Structured generation | Return answers and citation IDs |
| Citation validation | Reject unknown source IDs |
| Redis caching | Reduce repeated computation and API calls |
| SSE | Deliver progress and validated final answers |
| Langfuse | Monitor traces, latency and token usage |
| Docker Compose | Simplify local deployment |

## Current Limitations

- Single-corpus demonstration.
- No production tenant isolation or authentication.
- Limited evaluation dataset.
- Experimental relevance threshold.
- Citation ID validation does not guarantee claim-level entailment.
- SSE delivers progress events and complete validated answers,
  rather than live token-by-token generation.
- Document versioning and idempotent ingestion are planned.
- Production-scale load testing is pending.
