# Gemini + FAISS Hybrid RAG — Improvement Roadmap

## Overview
This document outlines a comprehensive set of improvements to transform the current RAG system into a production-grade, feature-rich platform.

---

## 1. Extended Document Loaders

### 1.1 New Format Support
| Format | Library | Use Case |
|--------|---------|----------|
| HTML | `beautifulsoup4`, `lxml` | Web pages, documentation |
| CSV | `pandas` | Structured data, logs |
| Excel (XLSX) | `openpyxl` | Spreadsheets, reports |
| JSON/JSONL | builtin | APIs, structured data |
| XML | `lxml` | Technical docs, feeds |
| PowerPoint | `python-pptx` | Presentations |
| Email (EML/MSG) | `emllib`, `extract-msg` | Email archives |
| EPUB | `ebooklib` | E-books |
| RTF | `striprtf` | Legacy documents |
| Markdown (enhanced) | `markdown-it-py` | Front-matter, tables, math |

### 1.2 Loader Enhancements
- **Metadata extraction**: author, creation date, modification date, custom properties
- **HTML**: CSS selector-based content extraction, boilerplate removal
- **CSV/Excel**: Row-to-chunk mapping with column headers as metadata
- **Recursive directory loading**: glob patterns, include/exclude filters
- **Parallel loading**: `ThreadPoolExecutor` for I/O-bound file loading

---

## 2. Advanced Retrieval

### 2.1 Reranking (Cross-Encoder)
- **Model**: `cross-encoder/ms-marco-MiniLM-L-6-v2` (via `sentence-transformers`) or Cohere rerank API
- **Integration**: Post-retrieval reranking of top-K candidates
- **Configuration**: `rerank_model`, `rerank_top_k`, `rerank_threshold`

### 2.2 Query Expansion
- **Methods**: 
  - LLM-based query rewriting (current `condense_question` enhanced)
  - Hypothetical Document Embeddings (HyDE)
  - Synonym expansion via WordNet / embedding neighbors
  - Step-back prompting for abstract queries

### 2.3 Learned Fusion
- Replace hand-tuned RRF/weighted with learned logistic regression or lightGBM
- Features: dense score, BM25 score, query length, document length, section match
- Train on golden set with implicit feedback

### 2.4 Advanced MMR
- Per-query lambda optimization
- Diversity measured by: embedding cosine, BM25 token overlap, section overlap
- Clustering-based diversity (k-means on candidate embeddings)

### 2.5 Filtered Retrieval
- Metadata filters: document name, date range, chunker type, custom tags
- Boolean filter DSL: `AND`, `OR`, `NOT` on metadata fields
- Integration with SQL `WHERE` clauses for pre-filtering

---

## 3. Enhanced Generation

### 3.1 Streaming Improvements
- Token-level streaming with partial citations
- Cancellation support for long generations
- Structured output: JSON schema for citations + answer

### 3.2 Answer Quality
- **Self-consistency**: Multiple generations, majority vote
- **Citation verification**: Check each [n] actually supports the claim
- **Uncertainty quantification**: "I don't know" when confidence < threshold
- **Chain-of-thought**: Optional reasoning trace

### 3.3 Multi-Document Synthesis
- Group hits by document, summarize per-doc, then synthesize
- Cross-document contradiction detection
- Timeline / chronological synthesis

---

## 4. UI Enhancements (Streamlit)

### 4.1 Conversation Management
- Persistent conversation history (SQLite)
- Branching conversations (fork from any message)
- Search conversations by content
- Export: Markdown, PDF, JSON, Anki cards

### 4.2 Document Management
- Tagging system for documents
- Document collections / workspaces
- Bulk operations: delete, re-ingest, export
- Visual chunk browser (highlight matches in source)

### 4.3 Retrieval Transparency
- Side-by-side comparison of retrieval modes
- Score distribution histograms
- "Why this chunk?" explanations
- Rerank impact visualization

### 4.4 Settings & Monitoring
- Live config editor (YAML) with validation
- Usage dashboard: API calls, tokens, latency, costs
- Health checks: index freshness, embedding drift detection

---

## 5. Async & Performance

### 5.1 Async Architecture
- `asyncio` throughout: embeddings, generation, retrieval
- Connection pooling for HTTP clients
- Semaphore-limited concurrent requests
- `async` CLI commands (`ingest_async`, `query_async`)

### 5.2 Caching
- Embedding cache: LRU + persistent (SQLite/Redis)
- Query cache: exact + semantic (embedding-based) deduplication
- BM25 index persisted to disk (already done, optimize rebuild)

### 5.3 Batch Processing
- Batch embedding API calls (already done)
- Batch generation for evaluation
- Parallel document ingestion with progress aggregation

### 5.4 Index Optimization
- FAISS HNSW for large indices (>100k vectors)
- IVF+PQ for memory-constrained environments
- Incremental index updates without full rebuild

---

## 6. Configuration & Operations

### 6.1 Configuration System
- **YAML config** (`config.yaml`) with environment overrides
- Pydantic `BaseSettings` for validation
- Config schema with JSON Schema export for IDE support
- Hot-reload for non-structural changes

### 6.2 Environment Profiles
- `dev`, `staging`, `prod` profiles
- Secrets management: `.env`, OS keyring, HashiCorp Vault, AWS Secrets Manager
- Feature flags for experimental features

### 6.3 Observability
- Structured logging (JSON) with correlation IDs
- Metrics: Prometheus `/metrics` endpoint
- Tracing: OpenTelemetry for LLM calls
- Health endpoint: `/healthz` for k8s probes

---

## 7. Evaluation & Quality

### 7.1 Extended Metrics
- **Ranking**: nDCG@k, MAP, MRR, Precision@k, Recall@k
- **Generation**: BLEU, ROUGE, BERTScore, LLM-as-judge (faithfulness, relevance)
- **End-to-end**: Answer correctness, citation accuracy, hallucination rate

### 7.2 Evaluation Framework
- Dataset versioning (DVC / git-lfs for golden sets)
- A/B testing framework for retrieval/generation configs
- Regression detection with statistical significance
- CI/CD integration: fail on metric regression

### 7.3 Synthetic Data Generation
- LLM-generated QA pairs from documents
- Adversarial queries (out-of-domain, trick questions)
- Coverage analysis: which doc sections have no golden questions

---

## 8. New Features

### 8.1 Document Summarization
- Hierarchical: section → document → collection
- Configurable length: bullet points, paragraph, page
- Extractive + abstractive options

### 8.2 Knowledge Graph Extraction
- Entity extraction (spaCy / LLM)
- Relation extraction
- Graph visualization in UI
- Graph-enhanced retrieval (GraphRAG)

### 8.3 Query Suggestions
- "People also asked" from history
- Document-driven question generation
- Auto-complete from indexed vocabulary

### 8.4 Citation Verification
- For each [n], verify claim ⊆ chunk text (entailment)
- Highlight unsupported claims in answer
- Auto-correct or flag hallucinated citations

### 8.5 Multi-Modal (Future)
- Image OCR + captioning (Gemini Vision)
- Table extraction + structured query
- Audio transcription + indexing

---

## 9. Developer Experience

### 9.1 SDK / Python API
```python
from rag import RAGClient

client = RAGClient.from_config("config.yaml")
answer = client.ask("What is the policy on remote work?")
# answer.text, answer.sources, answer.confidence
```

### 9.2 Plugin System
- Custom chunkers, retrievers, generators
- Hook points: `pre_ingest`, `post_retrieve`, `pre_generate`
- Plugin registry and marketplace

### 9.3 Testing Utilities
- `FakeClient` with configurable behavior (already exists)
- Property-based tests for chunkers (Hypothesis)
- Contract tests for retriever interface

---

## 10. Deployment & Scaling

### 10.1 Containerization
- Multi-stage Dockerfile (builder → runtime)
- Distroless base image
- Health checks, graceful shutdown

### 10.2 Orchestration
- Kubernetes manifests (Deployment, Service, HPA)
- Helm chart with values.yaml
- Horizontal scaling: stateless workers + shared index (NFS / S3 / pgvector)

### 10.3 Serverless
- Cloud Run / AWS Lambda / Azure Functions
- Cold-start optimization: pre-warmed embeddings
- Streaming responses via SSE / WebSockets

---

## Implementation Priority

| Phase | Focus | Est. Effort |
|-------|-------|-------------|
| 1 | Extended loaders, YAML config, async core | 2-3 weeks |
| 2 | Reranking, query expansion, filtered retrieval | 2-3 weeks |
| 3 | UI: conversations, document mgmt, transparency | 2-3 weeks |
| 4 | Evaluation framework, citation verification | 1-2 weeks |
| 5 | Summarization, KG extraction, query suggestions | 2-3 weeks |
| 6 | Deployment, observability, plugin system | 2-3 weeks |

---

## Acceptance Criteria for v2.0

- [ ] All loaders in §1.1 implemented and tested
- [ ] Cross-encoder reranking with configurable models
- [ ] YAML config with validation and hot-reload
- [ ] Persistent conversations with branching + export
- [ ] nDCG, MAP, LLM-as-judge evaluation
- [ ] Citation verification with entailment checking
- [ ] Docker + Helm deployment artifacts
- [ ] 90%+ test coverage, property-based tests
- [ ] Documentation: API reference, architecture, deployment guide