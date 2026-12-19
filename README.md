# Gemini + FAISS Hybrid RAG

A complete, local-first **Retrieval-Augmented Generation** workspace that runs on the Gemini API:
ingest PDF / DOCX / TXT / MD files, compare four chunking strategies, retrieve with dense, BM25,
hybrid or MMR search, and chat with grounded, cited answers in a Streamlit UI or from the CLI.

| Piece | Implementation |
|---|---|
| **Ingestion** | PDF / DOCX / TXT / MD → loaders → chunking (`semantic`, `recursive`, `markdown`, `fixed`) → Gemini embeddings → persisted |
| **Vector store** | **FAISS** (`IndexIDMap2` + `IndexFlatIP`, cosine similarity) saved to disk, with **SQLite** holding documents, chunk text, metadata and raw vectors (so FAISS rebuilds itself if the file is lost or corrupt) |
| **Retrieval** | `dense` (Gemini embeddings + FAISS), `bm25` (keyword), `hybrid` (dense + BM25 fused with RRF or weighted min-max), `mmr` (relevance + diversity) |
| **Generation** | LangChain Gemini chat model (`langchain-google-genai`), streaming answers grounded in the retrieved excerpts with `[n]` citations, optional follow-up question rewriting |
| **Evaluation** | `evaluate.py` benchmarks every retrieval mode on a golden question set (hit@k and MRR) |
| **Frontend** | Streamlit: upload & ingest, manage documents, tune chunking and retrieval live, chat with expandable sources |
| **Tests** | 64 offline tests (pytest) with a deterministic fake Gemini client — no API key or network needed |

---

## Architecture

```
            INGESTION                                         QUERY
 file ─► loader ─► chunker (semantic | recursive |      question ─► (optional rewrite follow-up)
        (PDF/DOCX/     markdown | fixed)                            │
         TXT/MD)            │                            ┌──────────┴──────────┐
                            ▼                    Gemini embed            BM25 (rank-bm25)
                  chunk embeddings               RETRIEVAL_QUERY          over all chunks
               (RETRIEVAL_DOCUMENT)                     │                      │
                            │                       FAISS top-N             keyword top-N
                            ▼                            └──── RRF / weighted fusion ──┐
      SQLite (text+meta+vectors) + faiss.index                                        ▼
               data/index/ (persistent)                          best-K chunks ─► Gemini (stream) ─► answer + [n] sources
```

**Semantic chunking** additionally embeds every sentence window with the `SEMANTIC_SIMILARITY` task
type during ingestion to find topic boundaries; the other three chunkers are purely local and need
only the final chunk embeddings.

## Project layout

```
insp2/
├── app.py                  # Streamlit frontend
├── ingest.py               # CLI: ingest / list / delete / clear
├── query.py                # CLI: ask questions
├── evaluate.py             # CLI: retrieval benchmark (hit@k, MRR)
├── requirements.txt
├── requirements-dev.txt    # + pytest
├── .env.example            # copy to .env and add your key
├── .gitignore
├── rag/
│   ├── __init__.py
│   ├── config.py           # Settings loaded from env / .env, plus retrieval + chunking defaults
│   ├── loaders.py          # PDF / DOCX / TXT / MD → text segments (+ page numbers)
│   ├── chunking.py         # Piece, SemanticChunker, RecursiveChunker, MarkdownChunker, FixedChunker
│   ├── gemini_client.py    # GeminiClient: embeddings + streaming generation, throttling, retries
│   ├── errors.py           # friendly_error(): readable messages for common API failures
│   ├── store.py            # Chunk, VectorStore: persistent FAISS + SQLite
│   ├── retrieval.py        # Hit, HybridRetriever: dense / bm25 / hybrid / mmr
│   ├── pipeline.py         # IngestionPipeline, RAGPipeline
│   └── evaluation.py       # GoldenItem, load_golden, first_hit_rank, evaluate_retrieval
├── data/
│   ├── sample/             # rag_overview.md, acme_handbook.md (bundled demo documents)
│   ├── golden.json         # 15 question → expected-substring pairs for evaluate.py
│   ├── index/              # created on first use: chunks.db + faiss.index (git-ignored)
│   └── uploads/            # originals uploaded via the UI (git-ignored)
└── tests/
    ├── conftest.py         # FakeClient + isolated Settings fixtures
    ├── test_chunking.py    ├── test_loaders.py     ├── test_store.py
    ├── test_retrieval.py   ├── test_pipeline.py    ├── test_client.py
    ├── test_evaluation.py  └── test_app_smoke.py
```

## Setup

**Requirements:** Python 3.10+ (developed and tested on Python 3.12) and a free Gemini API key from
<https://aistudio.google.com/apikey>.

### Windows (PowerShell)

```powershell
cd D:\3-2\insp2
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
# edit .env and set GEMINI_API_KEY=...   (or paste the key into the app sidebar)
```

### macOS / Linux (bash)

```bash
cd /path/to/insp2
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# edit .env and set GEMINI_API_KEY=...
```

Notes:
- Install dev dependencies with `pip install -r requirements-dev.txt` (adds `pytest`).
- `GOOGLE_API_KEY` is accepted as an alias for `GEMINI_API_KEY`. Placeholder values such as
  `your_api_key_here` are rejected with a clear message.
- If you are using an existing virtual environment, just install the requirements into it.

### Verify the installation offline

```powershell
python -m pytest -q
```

All 64 tests run without an API key or network access (they use a deterministic fake Gemini client
and Streamlit's `AppTest`).

## Quick start

```powershell
# 1. (optional) put your key in .env, or type it in the app sidebar
# 2. start the Streamlit UI
streamlit run app.py
```

Open <http://localhost:8501>. Either upload files (PDF, DOCX, TXT, MD) in the sidebar or click
**Ingest bundled sample docs** to index the two sample documents, then ask a question such as
*"How much is the home-office stipend?"*.

Or stay in the terminal:

```powershell
python ingest.py data/sample
python query.py "How much is the home-office stipend?"
python evaluate.py
```

## Using it

### Streamlit UI (`app.py`)

Sidebar:
- **Gemini API** — API key (defaults to the key from `.env`), generation model (override for the
  session; embedding model and dimension are shown read-only).
- **Ingest documents** — upload one or more files, choose a chunking strategy, fine-tune its settings
  in the *Chunking settings* expander, then click **Ingest uploaded files**; or ingest the bundled
  `data/sample` files in one click. Uploads are saved to `data/uploads/` and indexed by file name.
  The progress bar shows the current stage, and a per-file log reports `ingested`, `skipped` or
  `empty` (with chunk counts) or an error. Invalid chunk settings (e.g. overlap ≥ chunk size) are
  rejected before any API call.
- **Indexed documents** — document count, chunk count and vector dimension, per-document chunk count
  and chunker, a delete button (removes the document from SQLite, FAISS and `data/uploads/` if
  present), and **Reload index from disk** for ingesting from another process (e.g. the CLI).
- **Retrieval** — retrieval mode, top-K, hybrid fusion (`rrf` / `weighted`) and dense↔BM25 weight
  (alpha), or MMR lambda, plus a *Rewrite follow-ups* toggle and **Clear chat**.

Main area:
- Metrics (documents, chunks, embedding dimension) and the chat transcript.
- Answers stream token by token and are followed by an expandable **Sources** panel showing each
  retrieved chunk with its citation number `[n]`, file name, page (PDFs), section (Markdown
  headings), fused score, dense/BM25 rank and a quoted excerpt.
- When a follow-up is rewritten, the standalone search query is shown as a caption.
- Errors are translated into actionable messages (rate limit / quota, unknown model, invalid key).

State is cached with `st.cache_resource`; a chat message stores its answer and sources so they
survive Streamlit reruns.

### CLI

```powershell
# Ingest: pass files and/or folders (folders are scanned recursively for supported types)
python ingest.py data/sample
python ingest.py report.pdf notes.md --force
python ingest.py data/sample --chunker markdown --chunk-size 600 --chunk-overlap 100
python ingest.py data/sample --chunker semantic --percentile 85 --min-chars 200 --max-chars 1500 --overlap 1

# Inspect / manage the index
python ingest.py --list
python ingest.py --delete rag_overview.md
python ingest.py --clear

# Ask a question (hybrid is the default mode)
python query.py "How does hybrid retrieval work?" --top-k 5 --mode hybrid --alpha 0.5 --fusion rrf
python query.py "error E-4021" --mode bm25 --retrieve-only      # keyword-only search, no generation call
python query.py "home office stipend" --mode mmr --mmr-lambda 0.4
python query.py "policy POL-114" --mode hybrid --fusion weighted --alpha 0.3

# Evaluate retrieval modes against a golden set
python evaluate.py
python evaluate.py --modes bm25 hybrid --k 4 --fusion weighted --alpha 0.6 --verbose
python evaluate.py --golden path/to/my_golden.json
```

- Unchanged files (same SHA-256) are skipped unless `--force` is given. If the active chunking
  configuration changes, an unchanged file **is re-ingested automatically** and replaces the old
  version (see *Persistence*).
- `ingest.py` exits non-zero on configuration errors, when nothing could be ingested, or when
  every file failed; bad files do not abort the rest of the batch.
- `query.py` prints the streamed answer, then the sources with score and dense/BM25 ranks. With
  `--retrieve-only` it skips the generation call (and, in `bm25` mode, needs neither an API key nor
  any API call).
- If you ingest or delete documents from the CLI while the UI is open, click **Reload index from
  disk** in the sidebar.

## Chunking strategies

All chunkers return a list of `Piece(text, section)`. Selected with `--chunker` (CLI), the sidebar
selector (UI) or `CHUNKER` in `.env`. Page numbers are attached per PDF page; Markdown headings
become `section` metadata and are shown in citations and prompts.

| Strategy | How it splits | Settings (defaults) |
|---|---|---|
| `semantic` *(default)* | Embeds every sentence with its neighbours (`SEMANTIC_SIMILARITY`), splits where the cosine distance between consecutive windows exceeds the given percentile, then merges tiny groups, splits oversized ones and optionally prepends previous sentences as overlap | `breakpoint_percentile=90`, `buffer_size=1`, `min_chunk_chars=300`, `max_chunk_chars=1800`, `overlap_sentences=1` |
| `recursive` | Splits on the coarsest separator that works — paragraphs → lines → sentences → words — and merges units up to the size limit with character overlap | `chunk_size=800`, `chunk_overlap=120` |
| `markdown` | Splits on `#` / `##` / `###` headings, keeps the full heading path (`Doc > Section > Subsection`) as `section`; sections longer than `chunk_size` fall back to recursive splitting; heading-only sections are dropped | `chunk_size=800`, `chunk_overlap=120` |
| `fixed` | Fixed-size sliding window in characters, preferring whitespace boundaries and never starting the next window mid-word | `chunk_size=800`, `chunk_overlap=120` |

Defaults for the semantic chunker are not read from `.env`; override them per run with the CLI flags
`--percentile`, `--min-chars`, `--max-chars`, `--overlap` or the UI sliders, or change them in
`rag/config.py`. `chunk_size` / `chunk_overlap` come from `CHUNK_SIZE` / `CHUNK_OVERLAP` in `.env`.

### Document loaders (`rag/loaders.py`)

| Type | Behaviour |
|---|---|
| `.pdf` | One text segment per page with `page` metadata (empty pages skipped) via `pypdf` |
| `.docx` | Paragraphs **and tables in document body order** (table rows joined as `cell | cell`) via `python-docx` |
| `.txt`, `.md`, `.markdown` | Whole file as one segment (UTF-8, BOM stripped, de-hyphenated, NUL bytes removed) |

## Retrieval modes

`HybridRetriever.retrieve(query, top_k, alpha, fusion, mode, mmr_lambda)` accepts per-call
overrides; defaults come from `Settings` (`mode=hybrid`, `top_k=5`, `fusion=rrf`, `alpha=0.5`,
`rrf_k=60`, `mmr_lambda=0.5`, `candidate_multiplier=4`). Scores and ranks are recorded on every hit.

| Mode | What it does |
|---|---|
| `dense` | Embeds the query (`RETRIEVAL_QUERY`) and searches FAISS for the top-K most cosine-similar chunks (`IndexFlatIP` over L2-normalised vectors → exact inner-product search) |
| `bm25` | Tokenises the query (lowercase word tokens, stop words removed) and ranks chunks with `BM25Okapi`; keeps only positive scores, so pure stop-word queries return nothing. The BM25 index is rebuilt lazily whenever the corpus changes |
| `hybrid` | Fuses dense and BM25 candidate lists (each `fetch_k = max(top_k × 4, 20)`). `rrf`: `α/(k + rank_dense) + (1−α)/(k + rank_bm25)`; `weighted`: min-max normalised scores combined as `α·dense + (1−α)·bm25`. `alpha=1` uses dense only, `alpha=0` uses BM25 only |
| `mmr` | Fetches `fetch_k` dense candidates and greedily selects `top_k` maximising `λ·relevance − (1−λ)·max similarity to already selected chunks`; `λ=1` is pure relevance, `λ=0` is maximum diversity. Reported score is dense relevance |

Empty/whitespace queries and `top_k <= 0` return `[]`; an empty index returns `[]`. Invalid modes,
fusion names, or alpha / lambda values outside `[0, 1]` raise `ValueError` (shown as a
configuration error in the UIs).

## Persistence

Everything lives under `DATA_DIR` (default `./data`, resolved relative to the project root):

| Path | Role |
|---|---|
| `data/index/chunks.db` | SQLite — `documents` (name, sha256, n_chunks, created_at, `ingest_sig`, `chunker`), `chunks` (doc, chunk_idx, page, section, text, raw float32 embedding) and `meta` (dim, embed_model). Source of truth |
| `data/index/faiss.index` | FAISS `IndexIDMap2(IndexFlatIP)` using SQLite chunk ids as ids; written atomically (temp file + replace) after every change |
| `data/uploads/` | Originals uploaded through the UI (deleted together with the document) |

- On startup the FAISS index is loaded; if it is missing, unreadable, or its vector count no longer
  matches SQLite, it is **rebuilt automatically from the stored vectors** (no API calls).
- `VectorStore.reload()` re-syncs from disk without restarting the process (the UI's *Reload index
  from disk* button).
- **Re-ingestion rules:** a file is skipped only when its name, SHA-256 and a fingerprint of the
  *active* chunking settings (`ingest_sig`) all match the stored document. Editing the file,
  changing the relevant chunking settings (e.g. `--chunker markdown --chunk-size 600`, semantic
  percentile/min/max/overlap), or passing `--force` re-ingests and replaces the document. Settings
  that do not affect the active chunker do not trigger re-ingestion.
- Empty files/text produce an `empty` result and do not overwrite an existing document.
- **Embedding guard:** if the index already contains documents and `EMBED_DIM` or
  `GEMINI_EMBED_MODEL` differs from the stored metadata, the store raises a clear `ValueError`
  (shown by the CLI and the app) instead of silently mixing incompatible vectors. If the index is
  empty, the metadata is updated to the new values automatically. To start fresh, delete
  `data/index/` (the CLI's `--clear` also works).
- A document's identity is its **file name**: re-ingesting a different file with the same name
  replaces it. Two files with the same name in different folders therefore collide.

## Configuration

Copy `.env.example` to `.env`. Real environment variables take precedence over `.env`
(`load_dotenv` does not override existing variables).

| Variable | Default | Notes |
|---|---|---|
| `GEMINI_API_KEY` | – | Required. `GOOGLE_API_KEY` is accepted as an alias |
| `GEMINI_GEN_MODEL` | `gemini-3.5-flash-lite` | Override in `.env` or in the sidebar. Model names/limits change — check AI Studio |
| `GEMINI_EMBED_MODEL` | `gemini-embedding-001` | Changing it on a non-empty index raises an error; delete `data/index/` and re-ingest |
| `EMBED_DIM` | `768` | Requested embedding size (128–3072 for `gemini-embedding-001`); vectors are L2-normalised after truncation. Changing it on a non-empty index raises an error |
| `EMBED_BATCH_SIZE` | `32` | Texts per embedding request |
| `EMBED_MIN_INTERVAL` | `0.7` | Minimum seconds between embedding requests (free-tier throttle) |
| `CHUNKER` | `semantic` | `semantic`, `recursive`, `markdown` or `fixed` |
| `CHUNK_SIZE` | `800` | Characters, for recursive / markdown / fixed |
| `CHUNK_OVERLAP` | `120` | Characters, for recursive / markdown / fixed |
| `DATA_DIR` | `./data` | Location of `index/`, `uploads/` and the default `golden.json` |

Hard-coded defaults that can be overridden per run (CLI flags / UI controls / `rag/config.py`):

| Setting | Default | Where |
|---|---|---|
| `breakpoint_percentile` | `90.0` | `--percentile`, UI slider |
| `min_chunk_chars` / `max_chunk_chars` | `300` / `1800` | `--min-chars` / `--max-chars`, UI slider |
| `overlap_sentences` | `1` | `--overlap`, UI slider |
| `buffer_size` | `1` | `rag/config.py` (semantic window neighbours) |
| `max_retries` | `6` | `rag/config.py` (attempts for retryable errors) |
| `top_k`, `mode`, `fusion`, `alpha`, `rrf_k`, `mmr_lambda`, `candidate_multiplier` | `5`, `hybrid`, `rrf`, `0.5`, `60`, `0.5`, `4` | UI controls, CLI flags, `rag/config.py` |

The generation client does **not** send `temperature`, `top_p` or `top_k`: those sampling parameters
are deprecated for Gemini 3 models, and `langchain-google-genai` handles that automatically.

## How the key parts work

**Gemini client (`rag/gemini_client.py`).** `GeminiClient` wraps LangChain's
`GoogleGenerativeAIEmbeddings` and `ChatGoogleGenerativeAI` (which use the official `google-genai`
SDK). Embeddings are requested in batches with `task_type` (`RETRIEVAL_DOCUMENT`,
`RETRIEVAL_QUERY`, `SEMANTIC_SIMILARITY`), an explicit `output_dimensionality`, and L2-normalised
afterwards; the returned shape is validated. Requests are throttled by `EMBED_MIN_INTERVAL`.
Retries are owned by this class: SDK retries are disabled (`max_retries=1` is passed to LangChain),
and retryable statuses (`429, 500, 502, 503, 504`) are retried with the server-suggested delay
(plus a one-second margin) when present, otherwise exponential backoff (2 s, doubling, capped at
60 s). The HTTP status is detected through LangChain's exception wrapping (`__cause__` /
`__context__`), so `GoogleGenerativeAIError` wrapping a `429` is still retried. Streaming calls are
retried only before the first token has been emitted; once any text was shown, an error is raised.
Generation uses `[SystemMessage, HumanMessage]` message lists.

**Ingestion pipeline (`rag/pipeline.py`).** `IngestionPipeline.ingest_path(path, name=None,
force=False, progress=None)`:
1. Compute SHA-256 and the chunking signature; return `skipped` if the stored document matches
   (unless `force`).
2. Load segments with `load_file`.
3. Chunk each segment with the configured strategy (the semantic chunker receives a callback that
   embeds sentence windows with `SEMANTIC_SIMILARITY`); attach `page`, `section` and a global
   `chunk_idx`.
4. Embed all chunk texts with `RETRIEVAL_DOCUMENT` (progress is reported per batch).
5. `VectorStore.add_document(...)` replaces any same-named document and persists SQLite + FAISS.

It returns `IngestResult(name, status, n_chunks)` with status `ingested`, `skipped` or `empty`.
For semantic chunking, ingestion makes roughly one embedding request per batch of sentence windows
plus one per batch of final chunks; the other strategies only embed the final chunks.

**RAG pipeline (`rag/pipeline.py`).** `RAGPipeline` combines the retriever and client:
- `condense_question(question, history)` rewrites a follow-up into a standalone search query using
  the last 6 messages (one extra LLM call; best-effort — on any error the original question is
  used). With `rewrite=False`, the raw question is searched. The chat history (last 4 messages) is
  also included in the answer prompt so pronouns can be resolved.
- `build_prompt(question, hits, history)` formats each excerpt as
  `[i] Source: <doc> (page X, section: Y)` followed by the chunk text.
- `SYSTEM_PROMPT` instructs the model to answer **only** from the excerpts, cite them as `[1]`,
  `[2]`, and say it could not find the answer when the context is insufficient.
- `stream_answer(question, hits, history)` streams the answer; with no hits it yields a fallback
  message without calling the API.

**Vector store (`rag/store.py`).** SQLite is the source of truth and keeps raw embeddings as
`float32` BLOBs. `add_document` deletes an existing document with the same name, inserts the new
document and chunks in a transaction, then adds the vectors to FAISS with the SQLite ids and saves
the index atomically. `delete_document` removes vectors by id and cascades to chunks. `clear()`
wipes both stores and returns the number of removed documents. Lightweight schema migration on
startup adds newer columns (`section`, `ingest_sig`, `chunker`) to indexes created by older
versions. A per-store lock plus `check_same_thread=False` allow use from Streamlit's threaded
runtime.

**Evaluation (`evaluate.py`, `rag/evaluation.py`).** The golden file is a JSON list of
`{"question": "...", "expected": "..."}` objects; `expected` may also be a list, meaning "any of
these substrings". Matching is case-insensitive against the text of the top-k retrieved chunks for
each question. Two metrics are reported per mode:
- **hit@k** — fraction of questions where at least one of the top-k chunks contains an expected
  substring;
- **MRR** (mean reciprocal rank) — average of `1 / rank` of the first matching chunk (0 for misses).

`--verbose` lists the missed questions per mode. The bundled `data/golden.json` has 15 questions
(11 from the Acme handbook, 4 from the RAG overview). The default golden path is
`<DATA_DIR>/golden.json`. Evaluation covers **retrieval only** (no generation call is made):
`bm25` makes no API calls and works without an API key (`python evaluate.py --modes bm25`), while
`dense`, `hybrid` and `mmr` make one query-embedding request per question.

> The bundled golden questions were written from the sample documents, so keyword (`bm25`) search
> can match almost all of them. That makes the golden set a useful regression/sanity check for
> plumbing rather than a realistic difficulty benchmark — replace it with your own questions and
> documents to compare retrieval strategies meaningfully.

## Testing

```powershell
python -m pytest -q          # 64 tests, ~20 seconds, fully offline
python -m pytest tests/test_retrieval.py -q
```

The suite never calls Gemini:

- `tests/conftest.py` provides `FakeClient`: deterministic hashed bag-of-words embeddings
  (128-dim, L2-normalised, so shared vocabulary → high similarity) plus `generate` /
  `generate_stream` stubs, and a `make_settings` factory that points `DATA_DIR` at `tmp_path`.
- `test_chunking.py` — semantic splitting on topic shifts, overlap, edge cases and validation;
  recursive size/overlap/order guarantees; markdown section paths; fixed window behaviour;
  factory errors; chunking-signature rules.
- `test_loaders.py` — TXT/MD cleaning and empty files, DOCX paragraphs + tables in body order, a
  hand-built PDF asserting page numbers, unsupported extensions and missing files.
- `test_store.py` — add/search/persist, auto-rebuild of a missing or corrupted FAISS file,
  `reload()` across connections, replace/delete/clear, validation, dimension and embedding-model
  guards.
- `test_retrieval.py` — dense, BM25 (exact identifier `E-4021`, stop-word-only queries), hybrid
  with both fusions across alpha values (0 → BM25 only, 1 → dense only), invalid options, empty
  index, BM25 cache invalidation after corpus changes, MMR relevance vs. diversity with controlled
  vectors, `Hit.to_dict`.
- `test_pipeline.py` — ingestion statuses (`ingested`, `skipped`, `empty`, `force`, automatic
  re-ingest after a chunking change), semantic `SEMANTIC_SIMILARITY` + `RETRIEVAL_DOCUMENT`
  tasks, prompt formatting with page/section/history, streaming fallback, follow-up rewriting and
  its error fallback.
- `test_client.py` — key validation, status-code unwrapping from LangChain-wrapped errors, retry
  delay parsing, embedding batching/normalisation/progress/validation, throttling, retries on 429
  with server delay, non-retryable errors, bounded retries, message construction, stream retries
  before the first token (and no retry after partial output), `friendly_error` mapping.
- `test_evaluation.py` — golden file loading/validation, case-insensitive rank matching, hit@k/MRR
  computation and miss reporting, option forwarding.
- `test_app_smoke.py` — Streamlit `AppTest`: rendering with no key/documents, chunking-setting
  validation (overlap ≥ size disables ingestion), retrieval-control switching per mode, and a full
  offline flow with a fake client (ingest bundled samples → ask a question → sources attached →
  clear chat).

### What was verified without a live API key

Development had no valid Gemini API key, so verification was offline:

- All 64 tests pass, including the full Streamlit flow via `AppTest`.
- The Streamlit server starts headlessly and answers `/_stcore/health` with `ok` (HTTP 200).
- CLI argument validation, `--list` / `--delete` / `--clear`, `query.py --mode bm25
  --retrieve-only`, `evaluate.py --modes bm25` (the last two with no API key at all), and the
  friendly error output were exercised against a fake-populated index in a temporary data
  directory.
- A real request with an invalid key returns `400 INVALID_ARGUMENT (API key not valid)`, which the
  CLI reports as a friendly authentication error.

**Not verified live:** actual Gemini embedding vectors, generation quality/latency, current model
names and free-tier quotas, and the real end-to-end ingest/chat flow against Google's API. If a
model name has changed, set `GEMINI_GEN_MODEL` / `GEMINI_EMBED_MODEL` to a model available in
Google AI Studio.

## Free-tier tips

- Free-tier limits change; see <https://ai.google.dev/gemini-api/docs/rate-limits>.
- The client retries `429/5xx` automatically (honouring server-suggested delays) and throttles
  embedding requests with `EMBED_MIN_INTERVAL`.
- **Ingestion quota:** semantic chunking embeds every sentence window *and* the final chunks; large
  PDFs take a while. Use `recursive`, `markdown` or `fixed` chunking to embed only the final
  chunks, raise `EMBED_BATCH_SIZE`, or ingest a few files at a time.
- **Query quota:** one embedding call + one generation call per question, plus one generation call
  when follow-up rewriting triggers (only when there is chat history). Untick *Rewrite follow-ups*
  in the sidebar or omit the history in the CLI to save requests; `--mode bm25 --retrieve-only`
  makes no API call.
- On the free tier Google may use submitted content to improve its products — do not ingest
  confidential material.

## Troubleshooting

| Problem | Fix |
|---|---|
| `GEMINI_API_KEY is missing or still a placeholder` | Put a real key in `.env` (see `.env.example`) or type it in the sidebar. `GOOGLE_API_KEY` also works |
| `429 RESOURCE_EXHAUSTED` / quota messages persist | Wait for the quota window, switch to a lighter generation model via `GEMINI_GEN_MODEL`, ingest fewer files at once, or avoid semantic chunking |
| `404` / "Model not found" | Set `GEMINI_GEN_MODEL` / `GEMINI_EMBED_MODEL` to current model names from AI Studio |
| "The Gemini API key looks missing or invalid" | Check the key value, or that the key has the Generative Language API enabled |
| `Existing index was built with EMBED_DIM=…` / `embedding model …` | Match the setting to the existing index, or delete `data/index/` and re-ingest (or run `python ingest.py --clear`) |
| A file shows `empty` | Nothing extractable — a scanned/image PDF needs OCR first (e.g. `ocrmypdf`); empty text files are ignored |
| CLI ingest succeeded but the UI shows old documents | Click **Reload index from disk** in the sidebar |
| Streamlit upload has the same name as an earlier file/folder document | Documents are keyed by file name; the newer ingest replaces the older document |
| `faiss-cpu` install fails | Use Python 3.10–3.12 and `pip install faiss-cpu` (a recent pip helps) |

## Design notes and limitations

- **Exact search:** FAISS uses `IndexFlatIP` (exhaustive inner-product search), which is simple and
  exact but linear in the number of chunks; it is a good fit for personal/handbook-sized corpora.
  For large collections, swap `VectorStore._new_index()` for HNSW/IVF (note HNSW does not support
  `remove_ids`, so rebuild from SQLite on delete).
- **Retrieval quality:** there is no reranker or query expansion beyond optional follow-up
  rewriting. MMR and hybrid retrieval trade some relevance for diversity/lexical matching, which
  is why the evaluate script exists.
- **Chunking metadata:** PDFs are chunked page by page, so a chunk never spans pages (citations
  show `page N`); DOCX and TXT get no page/section metadata; Markdown `section` paths come from
  `#`/`##`/`###` headings.
- **Changing embedding settings** (`EMBED_DIM`, `GEMINI_EMBED_MODEL`) on a non-empty index requires
  clearing `data/index/` and re-ingesting; the store detects this rather than corrupting the index.
- **File identity** is the file name, not the full path (see *Persistence*).
- **Semantic chunking cost:** it makes extra embedding calls for sentence windows and needs an
  embedding function, so in offline tests only a fake embedder is used.
- **No token-based chunking:** chunk sizes are character budgets, as in the reference project.
- **Single-process assumptions:** the store tolerates Streamlit's threaded runtime and multiple
  processes reading the same files, but concurrent writers are not coordinated beyond SQLite
  transactions; ingest from one process at a time.
- **Privacy:** documents and questions go to the Gemini API (free tier may use content to improve
  products).

## Attribution

Built as a cleaned-up, extended version of the reference `rag_gemini_faiss` project (same overall
architecture: SQLite + FAISS persistence, hybrid retrieval, Streamlit UI and offline tests), using
ideas and sample content from the `rag_tutorial` project: multiple chunking strategies, retrieval
mode comparison and the Acme handbook. `data/sample/rag_overview.md` and
`data/sample/acme_handbook.md` are the bundled sample documents.
