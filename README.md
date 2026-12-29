# LegalRAG — Production-Oriented Legal Document Intelligence

A Retrieval-Augmented Generation (RAG) system designed for
accurate, citation-backed question answering over legal documents.

LegalRAG demonstrates how a basic RAG pipeline can be enhanced
with structure-aware document processing, hybrid retrieval,
cross-encoder reranking, evidence filtering, multi-level caching,
systematic evaluation and observability.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-green)
![Qdrant](https://img.shields.io/badge/Qdrant-VectorDB-red)
![Redis](https://img.shields.io/badge/Redis-Cache-red)
![Docker](https://img.shields.io/badge/Docker-Compose-blue)
![Version](https://img.shields.io/badge/Version-1.0-orange)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

## Problem Statement

Traditional RAG implementations frequently struggle with:

- Hallucinated legal clauses and unsupported answers.
- Poor retrieval of exact keywords and numerical values.
- Loss of context during fixed-size document chunking.
- Irrelevant retrieved passages.
- High latency caused by repeated embedding and LLM calls.
- Limited visibility into retrieval quality and generation costs.

LegalRAG explores architectural solutions to these challenges
through a measurable, evaluation-driven implementation.

## Key Features

### Document Intelligence

- PDF parsing using Docling.
- Structure-aware, section-based chunking.
- Preservation of section headings and page metadata.
- Dense and sparse vector indexing.

### Advanced Retrieval

- OpenAI semantic embeddings.
- BM25 sparse retrieval using FastEmbed.
- Hybrid search using Reciprocal Rank Fusion (RRF).
- ONNX-based cross-encoder reranking.
- Configurable relevance threshold.
- Insufficient-evidence fallback.

### Answer Generation

- Structured LLM responses.
- Context-grounded prompt instructions.
- Source, section and page-level citations.
- Citation ID validation.
- Rejection of unsupported or unanswerable questions.

### Performance Optimization

- Query embedding cache.
- Retrieval result cache.
- Generated answer cache.
- Redis-based cache expiration.
- Version-aware cache keys.

### API and Infrastructure

- FastAPI REST endpoints.
- Server-Sent Events (SSE) for progress updates.
- Redis-based rate limiting.
- Centralized exception handling.
- Service health endpoints.
- Docker Compose deployment.

### Observability and Evaluation

- Langfuse tracing.
- LLM token usage and generation cost monitoring.
- Retrieval and generation latency measurement.
- Ragas-based answer evaluation.
- Citation precision and recall evaluation.
- Relevance threshold experimentation.

### User Interface

- Streamlit chat interface.
- Source citation display.
- Response latency display.
- Insufficient-information notifications.
- Backend connectivity and error handling.

## Application Demo

### 1. Citation-Backed Question Answering

Answers grounded in retrieved document sections, with document names, section headings and page-level citations.

![Citation-Backed Question Answering](docs/screenshots/01-citation-backed-answer.png)

### 2. Multi-Clause Retrieval

Retrieves and synthesizes information across multiple contract sections within a single response.

![Multi-Clause Retrieval](docs/screenshots/02-multi-clause-retrieval.png)

### 3. Insufficient-Evidence Fallback

Abstains from answering when sufficient supporting evidence is unavailable.

![Insufficient-Evidence Fallback](docs/screenshots/03-insufficient-evidence-fallback.png)

### 4. FastAPI Backend

REST API returning structured answers, citations, answerability status and response latency.

![FastAPI Backend](docs/screenshots/04-fastapi-swagger.png)

### 5. LLM Observability

Langfuse traces showing retrieval, embedding, reranking, generation latency, token usage and generation cost.

![LLM Observability](docs/screenshots/05-langfuse-trace.png)

### 6. Offline Evaluation

Recorded evaluation scores covering faithfulness, factual correctness, answer relevancy and fallback behavior.

![Offline Evaluation](docs/screenshots/06-langfuse-evaluation.png)

These screenshots demonstrate prototype functionality. Response times vary depending on cache state, model initialization, external API latency and runtime conditions.

## Architecture

```mermaid
flowchart TD
    U[User] --> UI[Streamlit]
    UI --> API[FastAPI]
    API --> RL[Rate Limiter]
    RL --> AC{Answer Cache Hit?}

    AC -->|Yes| OUT[Response]
    AC -->|No| RC{Retrieval Cache Hit?}

    RC -->|No| H[Hybrid Retrieval]
    H --> Q[(Qdrant)]
    Q --> R[Cross-encoder Reranking]
    R --> F[Relevance Filtering]

    RC -->|Yes| C{Relevant Evidence?}
    F --> C

    C -->|No| FB[Insufficient Information]
    C -->|Yes| LLM[OpenAI Structured Generation]

    LLM --> V[Citation and Answerability Validation]
    V -->|Valid| OUT
    V -->|Invalid| FB
    FB --> OUT

    RL -.-> REDIS[(Redis)]
    AC -.-> REDIS
    RC -.-> REDIS
    API -.-> LF[Langfuse]
```

For detailed ingestion and retrieval architecture, see
[Architecture Documentation](docs/architecture.md).

## Technology Stack

| Layer | Technology |
|---|---|
| Programming Language | Python 3.11 |
| Backend | FastAPI |
| Frontend | Streamlit |
| LLM Integration | LangChain, OpenAI |
| Generation Model | GPT-4.1-mini |
| Embedding Model | text-embedding-3-small |
| Document Parsing | Docling, PyPDF |
| Vector Database | Qdrant |
| Sparse Retrieval | FastEmbed BM25 |
| Rank Fusion | Reciprocal Rank Fusion |
| Reranking | MiniLM Cross-encoder, ONNX |
| Caching | Redis |
| Observability | Langfuse |
| Evaluation | Ragas, Custom Metrics |
| Containerization | Docker, Docker Compose |

## RAG Pipeline Evolution

The repository preserves multiple retrieval approaches
to demonstrate the evolution from basic to advanced RAG.

| Capability | Baseline | Advanced |
|---|---|---|
| PDF parsing | PyPDF | Docling |
| Chunking | Fixed-size | Section-aware |
| Dense retrieval | Yes | Yes |
| Sparse retrieval | No | BM25 |
| Hybrid search | No | RRF |
| Cross-encoder reranking | No | Yes |
| Relevance filtering | No | Yes |
| Structured citations | No | Yes |
| Multi-level caching | No | Yes |
| Observability | Limited | Langfuse |

The baseline generates textual source references.
The advanced pipeline returns structured citation metadata
and validates citation identifiers.

## Evaluation Results

### Retrieval Quality

An initial controlled comparison used two answerable queries
against a synthetic Master Service Agreement.

| Metric | Baseline | Structure-aware |
|---|---:|---:|
| Hit@1 | 50% | 100% |
| MRR@3 | 0.75 | 1.00 |
| Recall@3 | 100% | 100% |

These results illustrate the potential benefit of preserving
document section boundaries.

### Relevance Threshold Optimization

A threshold sweep was conducted using a small labeled dataset.

| Metric | Threshold -7.0 | Threshold -5.5 |
|---|---:|---:|
| Retrieval Precision | 56.25% | 79.17% |
| Retrieval Recall | 100% | 100% |
| Unanswerable Query Rejection | 100% | 100% |
| Average Accepted Chunks | 2.0 | 1.4 |

The selected experimental threshold reduced the number of
accepted context chunks by 30% while preserving recall on
the tuning dataset.

### Generation Quality

Latest recorded offline evaluation:

| Metric | Result |
|---|---:|
| Faithfulness | 95.83% |
| Factual Correctness | 95.00% |
| Answer Relevancy | 81.60% |
| Answerability Accuracy | 100% |
| Fallback Recall | 100% |
| False Answer Rate | 0% |
| False Rejection Rate | 0% |
| Citation Precision | 100% |
| Citation Recall | 100% |
| Average Response Latency | 1.85 seconds |
| P95 Response Latency | 2.85 seconds |

### Evaluation Scope

The evaluation dataset contains 10 questions:

- 8 answerable questions.
- 2 unanswerable questions.

Question categories include direct questions, semantic
paraphrases, exact keyword matching, multi-clause questions,
misleading questions and unanswerable questions.

The reported results are prototype measurements using a
single synthetic contract. They are not representative of
production-scale legal document workloads.

Generation quality was assessed using LLM-based evaluation.
Citation precision and recall measure expected section
matching, not claim-level legal correctness.

The relevance threshold was tuned on the same small dataset.
Independent held-out evaluation is planned.

## Caching Performance

Three caching layers were implemented and benchmarked.

| Cache Layer | Cache Miss | Average Cache Hit | Speedup |
|---|---:|---:|---:|
| Query Embedding | 1201.02 ms | 14.83 ms | 80.98x |
| Retrieval Results | 159.86 ms | 0.89 ms | 178.94x |
| Generated Answer | 4163.41 ms | 0.97 ms | 4306.23x |

Each benchmark measured one cache miss followed by four
repeated cache hits for the same query.

Lower-level caches may already have been warm during
retrieval and answer-cache benchmarks.

These measurements demonstrate repeated-query optimization,
not general production throughput or cold-start performance.

## Project Structure

    legal-rag/
    ├── app/
    │   ├── api/
    │   ├── core/
    │   ├── ingestion/
    │   ├── retrieval/
    │   ├── generation/
    │   ├── config.py
    │   └── main.py
    ├── baseline/
    ├── documents/
    ├── evaluation/
    ├── experiments/
    ├── frontend/
    ├── docs/
    ├── tests/
    ├── Dockerfile
    ├── docker-compose.yml
    ├── requirements.txt
    ├── requirements-dev.txt
    ├── pytest.ini
    ├── .env.example
    └── README.md

## Getting Started

### Prerequisites

- Docker and Docker Compose.
- Python 3.11 for local development.
- Authorized access to the OpenAI API.
- Optional Langfuse configuration.
- Sufficient disk space for container images and ML models.

### 1. Clone the Repository

    git clone https://github.com/BajibabuProjects/legal-rag.git
    cd legal-rag

### 2. Configure Environment Variables

    cp .env.example .env

Configure the required OpenAI API credentials in `.env`.

Langfuse is optional and can be disabled using:

    LANGFUSE_ENABLED=false

Never commit API credentials or the private `.env` file.

### 3. Start Infrastructure

    docker compose up -d qdrant redis

Wait until Qdrant and Redis are ready.

### 4. Build Application Images

    docker compose build api frontend

The initial backend build may take considerable time and
disk space because of document-processing and ML dependencies.

### 5. Initialize Document Collections

For a fresh installation, run:

    docker compose run --rm --no-deps api python -m baseline.ingest

    docker compose run --rm --no-deps api python -m app.ingestion.ingest

    docker compose run --rm --no-deps api python -m app.ingestion.hybrid_ingest

The repository includes a synthetic Master Service Agreement
for demonstration.

Run ingestion only once for each fresh collection.
Idempotent ingestion is planned for a future release.

### 6. Start Application

    docker compose up -d

### 7. Access Services

| Service | URL |
|---|---|
| Streamlit UI | http://localhost:8501 |
| FastAPI Swagger | http://localhost:8000/docs |
| API Health | http://localhost:8000/health |
| Qdrant Dashboard | http://localhost:6333/dashboard |

## API Reference

### Baseline Question Answering

    POST /api/v1/ask

### Advanced Question Answering

    POST /api/v1/ask/advanced

Example request:

```json
{
  "question": "What is the termination notice period for convenience?"
}
```

Example response (illustrative):

```json
{
  "question": "What is the termination notice period for convenience?",
  "answer": "Either party may terminate the agreement by providing 90 days' prior written notice.",
  "citations": [
    {
      "id": "S1",
      "source": "master_service_agreement.pdf",
      "section": "4. Termination for Convenience",
      "pages": [1]
    }
  ],
  "is_answerable": true,
  "fallback_reason": null,
  "latency_ms": 1850.0,
  "pipeline": "advanced"
}
```

### Streaming Question Answering

    POST /api/v1/ask/stream

The SSE endpoint delivers processing status, a complete
validated answer and completion events.

It does not currently expose unvalidated token-by-token
LLM output.

### Health Endpoints

    GET /health
    GET /health/qdrant

## Running Evaluation

Install development dependencies in a Python 3.11
virtual environment:

    pip install -r requirements-dev.txt

Ensure the required document collections and services
are available.

### Retrieval Evaluation

    CACHE_ENABLED=false python -m evaluation.retrieval_evaluator

### Generation Dataset

    CACHE_ENABLED=false python -m evaluation.generation_dataset_builder

### Ragas Evaluation

    python -m evaluation.ragas_evaluator

### Citation Evaluation

    python -m evaluation.citation_evaluator

### Threshold Evaluation

    python -m evaluation.threshold_dataset_builder
    python -m evaluation.threshold_evaluator

Evaluation may incur external API usage costs.

Historical evaluation results are retained in the
evaluation directory for reference.

## Observability

Langfuse integration provides visibility into:

- End-to-end request traces.
- Query embedding latency.
- Hybrid retrieval latency.
- Cross-encoder reranking latency.
- LLM generation latency.
- Generation token usage and cost.
- Answerability and fallback metadata.
- Offline evaluation scores.

Raw input and output capture is disabled in the custom
tracing decorators to reduce sensitive-content exposure.

A complete production privacy and security review
has not yet been performed.

## Security and Reliability

Current prototype safeguards include:

- Environment-based secret configuration.
- Localhost-bound Docker service ports.
- Request input validation.
- Redis-based rate limiting.
- Document-as-data prompt instructions.
- Relevance-based evidence filtering.
- Structured response validation.
- Citation identifier validation.
- Centralized exception handling.

These measures do not constitute a complete production
security architecture.

## Roadmap

### Version 1.1 — Document Lifecycle

- Document upload API.
- Document registry.
- Deterministic chunk identifiers.
- Duplicate detection.
- Idempotent ingestion.
- Document versioning.
- Automatic cache invalidation.

### Version 1.2 — Enterprise Retrieval Evaluation

- Larger synthetic document corpus.
- 50+ labeled evaluation questions.
- Complex tables and nested document sections.
- Independent held-out evaluation.
- Multi-document retrieval.
- Claim-level citation verification.

### Version 1.3 — Production Hardening

- Authentication and authorization.
- Tenant isolation.
- Asynchronous ingestion workers.
- Distributed concurrency controls.
- Load and stress testing.
- Automated security and integration tests.
- CI/CD pipeline.
- Container image optimization.

### Version 2.0 — Agentic RAG

- Query decomposition.
- Intelligent retrieval routing.
- Iterative retrieval.
- Query rewriting.
- Bounded agent workflows.

## Current Limitations

- Single-corpus prototype.
- Limited synthetic evaluation dataset.
- No authentication or tenant isolation.
- No production-scale load testing.
- Experimental relevance threshold.
- Limited complex-table handling.
- No idempotent document ingestion.
- Automated test suite is not yet implemented.
- Fresh-install portability verification is pending.

## Disclaimer

LegalRAG is an educational and engineering demonstration.

The included contract is synthetic. Generated answers are
intended to demonstrate document retrieval and are not
professional legal advice.

## Project Status

Version 1.0 — Production-Oriented RAG Prototype

The project demonstrates practical RAG architecture,
retrieval optimization, evaluation, caching, observability
and containerized application deployment.
