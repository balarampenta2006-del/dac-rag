"""Streamlit front-end for the Gemini + FAISS hybrid RAG system.

Run:  streamlit run app.py
"""
from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import streamlit as st

from rag.chunking import CHUNKER_NAMES
from rag.config import BASE_DIR, Config, Settings, get_config
from rag.errors import friendly_error
from rag.gemini_client import GeminiClient
from rag.loaders import SUPPORTED_EXTENSIONS
from rag.pipeline import IngestionPipeline, RAGPipeline
from rag.retrieval import FUSION_METHODS, RETRIEVAL_MODES
from rag.store import VectorStore

# Load config
config = get_config()
BASE = Settings.from_config(config)
UI_CFG = config.ui

st.set_page_config(
    page_title=UI_CFG.page_title,
    page_icon=UI_CFG.page_icon,
    layout=UI_CFG.layout,
)

CHUNKER_LABELS = {
    "semantic": "Semantic — split on topic shifts (embeddings)",
    "recursive": "Recursive — paragraphs → lines → sentences",
    "markdown": "Markdown — split on headings, keep sections",
    "fixed": "Fixed-size — sliding character window",
}
MODE_LABELS = {
    "hybrid": "Hybrid — dense + BM25 fusion",
    "dense": "Dense — semantic similarity (FAISS)",
    "bm25": "Keyword — BM25 only",
    "mmr": "MMR — relevant + diverse",
}


def _index_of(options: tuple[str, ...] | list[str], value: str) -> int:
    return options.index(value) if value in options else 0


# =============================================================================
# Conversation Persistence (SQLite)
# =============================================================================

class ConversationStore:
    """SQLite-backed conversation storage."""

    def __init__(self, db_path: str | Path):
        self.path = Path(db_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode = WAL")
        self._init_db()

    def _init_db(self) -> None:
        self.conn.executescript("""
            CREATE TABLE IF NOT EXISTS conversations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                branch_from INTEGER REFERENCES conversations(id)
            );
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                sources TEXT,  -- JSON
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_messages_conv ON messages(conversation_id);
        """)
        self.conn.commit()

    def create(self, title: str = "New Conversation", branch_from: int | None = None) -> int:
        now = time.strftime("%Y-%m-%d %H:%M:%S")
        cur = self.conn.cursor()
        cur.execute(
            "INSERT INTO conversations(title, created_at, updated_at, branch_from) VALUES(?, ?, ?, ?)",
            (title, now, now, branch_from),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def list(self) -> list[dict]:
        rows = self.conn.execute(
            "SELECT * FROM conversations ORDER BY updated_at DESC"
        ).fetchall()
        return [dict(r) for r in rows]

    def get(self, conv_id: int) -> dict | None:
        row = self.conn.execute("SELECT * FROM conversations WHERE id = ?", (conv_id,)).fetchone()
        return dict(row) if row else None

    def update_title(self, conv_id: int, title: str) -> None:
        now = time.strftime("%Y-%m-%d %H:%M:%S")
        self.conn.execute(
            "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?",
            (title, now, conv_id),
        )
        self.conn.commit()

    def delete(self, conv_id: int) -> None:
        self.conn.execute("DELETE FROM conversations WHERE id = ?", (conv_id,))
        self.conn.commit()

    def save_messages(self, conv_id: int, messages: list[dict]) -> None:
        now = time.strftime("%Y-%m-%d %H:%M:%S")
        self.conn.execute("DELETE FROM messages WHERE conversation_id = ?", (conv_id,))
        for msg in messages:
            sources_json = json.dumps(msg.get("sources", []))
            self.conn.execute(
                "INSERT INTO messages(conversation_id, role, content, sources, created_at) VALUES(?, ?, ?, ?, ?)",
                (conv_id, msg["role"], msg["content"], sources_json, now),
            )
        self.conn.execute(
            "UPDATE conversations SET updated_at = ? WHERE id = ?", (now, conv_id)
        )
        self.conn.commit()

    def load_messages(self, conv_id: int) -> list[dict]:
        rows = self.conn.execute(
            "SELECT * FROM messages WHERE conversation_id = ? ORDER BY id", (conv_id,)
        ).fetchall()
        messages = []
        for r in rows:
            msg = dict(r)
            msg["sources"] = json.loads(msg["sources"]) if msg["sources"] else []
            messages.append(msg)
        return messages

    def export_conversation(self, conv_id: int) -> dict | None:
        conv = self.get(conv_id)
        if not conv:
            return None
        messages = self.load_messages(conv_id)
        return {"conversation": conv, "messages": messages}


@st.cache_resource(show_spinner=False)
def get_conversation_store(db_path: str) -> ConversationStore:
    return ConversationStore(db_path)


# =============================================================================
# Cached Resources
# =============================================================================

@st.cache_resource(show_spinner=False)
def get_store(index_dir: str, dim: int, embed_model: str) -> VectorStore:
    return VectorStore(Path(index_dir), dim, embed_model)


@st.cache_resource(show_spinner=False)
def get_client(api_key: str, embed_model: str, gen_model: str, dim: int) -> GeminiClient:
    return GeminiClient(
        replace(BASE, api_key=api_key, embed_model=embed_model, gen_model=gen_model, embed_dim=dim)
    )


@st.cache_resource(show_spinner=False)
def get_rag(_store: VectorStore, _client: GeminiClient, api_key: str, gen_model: str) -> RAGPipeline:
    return RAGPipeline(_store, _client, replace(BASE, api_key=api_key, gen_model=gen_model))


# =============================================================================
# UI Helpers
# =============================================================================

def render_sources(sources: list[dict]) -> None:
    with st.expander(f"📎 Sources ({len(sources)})"):
        for source in sources:
            location = []
            if source.get("page"):
                location.append(f"page {source['page']}")
            if source.get("section"):
                location.append(source["section"])
            location_text = f" · {' · '.join(location)}" if location else ""
            st.markdown(f"**[{source['n']}] {source['source']}**{location_text}")

            ranks = []
            if source.get("dense_rank"):
                ranks.append(f"dense #{source['dense_rank']}")
            if source.get("bm25_rank"):
                ranks.append(f"bm25 #{source['bm25_rank']}")
            meta = f"score {source['score']}" + (f" · {' · '.join(ranks)}" if ranks else "")
            st.caption(meta)

            text = source["text"]
            excerpt = text[:900] + ("…" if len(text) > 900 else "")
            st.markdown("\n".join(f"> {line}" for line in excerpt.splitlines()))
            st.divider()


def run_ingest(store: VectorStore, client: GeminiClient, cfg: Settings, targets: list[tuple[Path, str]], force: bool) -> list[str]:
    ingestor = IngestionPipeline(store, client, cfg)
    total = max(len(targets), 1)
    bar = st.progress(0.0, text="Starting…")
    log: list[str] = []
    for index, (path, label) in enumerate(targets):
        def progress(stage: str, frac: float, _label: str = label, _index: int = index) -> None:
            overall = (_index + min(max(frac, 0.0), 1.0)) / total
            bar.progress(min(max(overall, 0.0), 1.0), text=f"{_label}: {stage}")

        try:
            result = ingestor.ingest_path(path, force=force, progress=progress)
            icon = {"ingested": "✅", "skipped": "⏭️", "empty": "⚠️"}.get(result.status, "•")
            log.append(f"{icon} {result.name}: {result.status} ({result.n_chunks} chunks)")
        except Exception as exc:
            log.append(f"❌ {label}: {friendly_error(exc)}")
    return log


def export_conversation_json(messages: list[dict]) -> str:
    """Export conversation as JSON."""
    return json.dumps({"messages": messages}, indent=2, ensure_ascii=False)


def export_conversation_markdown(messages: list[dict]) -> str:
    """Export conversation as Markdown."""
    lines = ["# Conversation Export\n"]
    for msg in messages:
        role = msg["role"].capitalize()
        lines.append(f"## {role}\n\n{msg['content']}\n")
        if msg.get("sources"):
            lines.append("**Sources:**")
            for src in msg["sources"]:
                loc = []
                if src.get("page"):
                    loc.append(f"p.{src['page']}")
                if src.get("section"):
                    loc.append(src["section"])
                loc_str = f" ({', '.join(loc)})" if loc else ""
                lines.append(f"- [{src['n']}] {src['source']}{loc_str} — score: {src['score']:.4f}")
            lines.append("")
    return "\n".join(lines)


# =============================================================================
# Session State
# =============================================================================

ss = st.session_state
ss.setdefault("messages", [])
ss.setdefault("uploader_key", 0)
ss.setdefault("ingest_log", [])
ss.setdefault("current_conversation_id", None)
ss.setdefault("conversation_title", "New Conversation")

# Load conversation store
conv_store = get_conversation_store(UI_CFG.conversations_db)


# =============================================================================
# Initialize Store & Client
# =============================================================================

try:
    store = get_store(str(BASE.index_dir), BASE.embed_dim, BASE.embed_model)
    stats = store.stats()
    if stats["chunks"] != stats["vectors"]:
        store.reload()
except ValueError as exc:
    st.error(str(exc))
    st.stop()

api_key = BASE.api_key
gen_model = BASE.gen_model

client: GeminiClient | None = None
if api_key:
    try:
        client = get_client(api_key, BASE.embed_model, gen_model, BASE.embed_dim)
    except ValueError as exc:
        st.warning(str(exc))


# =============================================================================
# Sidebar
# =============================================================================

with st.sidebar:
    st.title(f"{UI_CFG.page_icon} {UI_CFG.page_title}")
    st.caption("Hybrid retrieval over your documents")

    # --- Conversation Management ---
    if UI_CFG.persist_conversations:
        st.subheader("💬 Conversations")

        convs = conv_store.list()
        if convs:
            # Select conversation
            conv_options = {f"{c['title']} ({c['updated_at'][:16]})": c['id'] for c in convs}
            conv_options["➕ New conversation"] = -1

            selected_label = st.selectbox(
                "Select conversation",
                list(conv_options.keys()),
                index=0 if ss.current_conversation_id is None else
                next((i for i, (k, v) in enumerate(conv_options.items()) if v == ss.current_conversation_id), 0),
            )

            selected_id = conv_options[selected_label]

            if selected_id == -1:
                # New conversation
                if ss.current_conversation_id is not None:
                    if st.button("Create new conversation", width="stretch"):
                        ss.current_conversation_id = None
                        ss.messages = []
                        ss.conversation_title = "New Conversation"
                        st.rerun()
            elif selected_id != ss.current_conversation_id:
                # Switch conversation
                ss.current_conversation_id = selected_id
                ss.messages = conv_store.load_messages(selected_id)
                ss.conversation_title = conv_store.get(selected_id)["title"]
                st.rerun()

            # Conversation actions
            col1, col2, col3 = st.columns(3)
            with col1:
                if st.button("💾 Save", width="stretch", disabled=ss.current_conversation_id is None):
                    if ss.current_conversation_id:
                        conv_store.save_messages(ss.current_conversation_id, ss.messages)
                        st.toast("Saved!")
            with col2:
                if st.button("📤 Export", width="stretch", disabled=ss.current_conversation_id is None):
                    if ss.current_conversation_id:
                        export_data = conv_store.export_conversation(ss.current_conversation_id)
                        if export_data:
                            st.download_button(
                                "Download JSON",
                                data=json.dumps(export_data, indent=2),
                                file_name=f"conversation_{ss.current_conversation_id}.json",
                                mime="application/json",
                            )
            with col3:
                if st.button("🗑️ Delete", width="stretch", disabled=ss.current_conversation_id is None):
                    if ss.current_conversation_id:
                        conv_store.delete(ss.current_conversation_id)
                        ss.current_conversation_id = None
                        ss.messages = []
                        st.rerun()
        else:
            st.caption("No saved conversations yet.")

        st.divider()

    # --- Ingestion ---
    st.subheader("📥 Ingest documents")
    files = st.file_uploader(
        "Upload files",
        type=[ext.lstrip(".") for ext in sorted(SUPPORTED_EXTENSIONS)],
        accept_multiple_files=True,
        key=f"uploader_{ss.uploader_key}",
    )
    chunker_name = st.selectbox(
        "Chunking strategy",
        CHUNKER_NAMES,
        index=_index_of(CHUNKER_NAMES, BASE.chunker),
        format_func=lambda name: CHUNKER_LABELS.get(name, name),
    )
    with st.expander("Chunking settings"):
        if chunker_name == "semantic":
            pct = st.slider(
                "Breakpoint percentile", 50, 99, int(BASE.breakpoint_percentile),
                help="Higher = fewer, larger chunks.",
            )
            low_default = min(max(int(BASE.min_chunk_chars), 100), 6000)
            high_default = min(max(int(BASE.max_chunk_chars), low_default), 6000)
            min_c, max_c = st.slider(
                "Chunk size range (chars)", 100, 6000, (low_default, high_default), step=50,
            )
            overlap = st.slider("Overlap (sentences)", 0, 3, int(BASE.overlap_sentences))
            chunk_size, chunk_overlap = BASE.chunk_size, BASE.chunk_overlap
        else:
            chunk_size = st.slider(
                "Chunk size (chars)", 100, 4000, min(max(int(BASE.chunk_size), 100), 4000), step=50,
            )
            chunk_overlap = st.slider(
                "Chunk overlap (chars)", 0, 500, min(max(int(BASE.chunk_overlap), 0), 500), step=10,
            )
            pct = BASE.breakpoint_percentile
            min_c, max_c = BASE.min_chunk_chars, BASE.max_chunk_chars
            overlap = BASE.overlap_sentences
        force = st.checkbox("Force re-ingest unchanged files", False)

    settings_ok = True
    if chunker_name == "semantic":
        if max_c < min_c:
            settings_ok = False
            st.error("Max chunk size must be >= min chunk size.")
    elif chunk_overlap >= chunk_size:
        settings_ok = False
        st.error("Chunk overlap must be smaller than chunk size.")

    cfg = replace(
        BASE,
        api_key=api_key,
        gen_model=gen_model,
        chunker=chunker_name,
        chunk_size=int(chunk_size),
        chunk_overlap=int(chunk_overlap),
        breakpoint_percentile=float(pct),
        min_chunk_chars=int(min_c),
        max_chunk_chars=int(max_c),
        overlap_sentences=int(overlap),
    )
    can_ingest = client is not None and settings_ok

    if st.button(
        "Ingest uploaded files", type="primary", disabled=not (can_ingest and files), width="stretch",
    ):
        BASE.uploads_dir.mkdir(parents=True, exist_ok=True)
        targets: list[tuple[Path, str]] = []
        for uploaded in files or []:
            safe_name = Path(uploaded.name).name
            destination = BASE.uploads_dir / safe_name
            destination.write_bytes(uploaded.getbuffer())
            targets.append((destination, safe_name))
        ss.ingest_log = run_ingest(store, client, cfg, targets, force)
        ss.uploader_key += 1
        st.rerun()

    if st.button(
        "Ingest bundled sample docs",
        disabled=not can_ingest,
        width="stretch",
        help="Ingest the files in data/sample with the chunking settings above.",
    ):
        sample_targets = [
            (path, path.name)
            for path in sorted((BASE_DIR / "data" / "sample").glob("*"))
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
        ]
        if sample_targets:
            ss.ingest_log = run_ingest(store, client, cfg, sample_targets, force)
            st.rerun()
        else:
            st.warning("No sample documents found in data/sample.")

    for line in ss.ingest_log:
        st.caption(line)

    # --- Document Management ---
    st.subheader("🗂️ Indexed documents")
    sidebar_stats = store.stats()
    st.caption(
        f"{sidebar_stats['documents']} docs · {sidebar_stats['chunks']} chunks · "
        f"dim {sidebar_stats['dim']} · `{BASE.index_dir.name}/`"
    )

    docs = store.list_documents()
    if not docs:
        st.caption("No documents indexed yet.")
    else:
        # Document filter
        filter_text = st.text_input("🔍 Filter documents", placeholder="Search by name...").lower()
        filtered_docs = [d for d in docs if filter_text in d["name"].lower()]

        for doc in filtered_docs:
            col1, col2 = st.columns([5, 1])
            col1.markdown(f"**{doc['name']}**")
            meta_bits = [f"{doc['n_chunks']} chunks"]
            if doc.get("chunker"):
                meta_bits.append(doc["chunker"])
            col1.caption(" · ".join(meta_bits))
            if col2.button("🗑", key=f"del_{doc['doc_id']}", help="Delete from index"):
                store.delete_document(doc["name"])
                (BASE.uploads_dir / doc["name"]).unlink(missing_ok=True)
                st.rerun()

    if st.button("↻ Reload index from disk", width="stretch"):
        store.reload()
        st.rerun()

    # --- Retrieval Settings ---
    st.subheader("🔎 Retrieval")
    mode = st.selectbox(
        "Retrieval mode",
        RETRIEVAL_MODES,
        index=_index_of(RETRIEVAL_MODES, BASE.mode),
        format_func=lambda name: MODE_LABELS.get(name, name),
    )
    top_k = st.slider("Top-K chunks", 1, 15, int(BASE.top_k))
    fusion, alpha, mmr_lambda = BASE.fusion, BASE.alpha, BASE.mmr_lambda

    if mode == "hybrid":
        alpha = st.slider(
            "Dense ↔ BM25 weight", 0.0, 1.0, float(BASE.alpha), 0.05,
            help="1.0 = semantic only, 0.0 = keyword only",
        )
        fusion = st.selectbox(
            "Fusion",
            FUSION_METHODS,
            index=_index_of(FUSION_METHODS, BASE.fusion),
            help="RRF = Reciprocal Rank Fusion; weighted = min-max normalised scores",
        )
    elif mode == "mmr":
        mmr_lambda = st.slider(
            "MMR lambda", 0.0, 1.0, float(BASE.mmr_lambda), 0.05,
            help="1.0 = relevance only, 0.0 = maximum diversity",
        )

    # Advanced retrieval options
    with st.expander("Advanced retrieval"):
        if config.retrieval.rerank.enabled:
            st.checkbox("Enable reranking", value=True, disabled=True)
            st.caption(f"Model: {config.retrieval.rerank.model}")
        else:
            st.checkbox("Enable reranking", value=False, disabled=True)
            st.caption("Configure in config.yaml")

        if config.retrieval.query_expansion.enabled:
            st.checkbox("Enable query expansion", value=True, disabled=True)
            st.caption(f"Method: {config.retrieval.query_expansion.method}")
        else:
            st.checkbox("Enable query expansion", value=False, disabled=True)
            st.caption("Configure in config.yaml")

    rewrite = st.checkbox(
        "Rewrite follow-ups (+1 LLM call)", True,
        help="Turn a follow-up question into a standalone search query using chat history.",
    )

    if st.button("Clear chat", width="stretch"):
        ss.messages = []
        st.rerun()


# =============================================================================
# Main Chat Area
# =============================================================================

stats = store.stats()
has_docs = stats["chunks"] > 0

# Title with conversation indicator
col1, col2 = st.columns([4, 1])
with col1:
    st.title("Chat with your documents")
with col2:
    if UI_CFG.persist_conversations and ss.current_conversation_id:
        st.caption(f"💬 {ss.conversation_title}")

st.caption(
    "Hybrid retrieval (Gemini embeddings + FAISS + BM25) · multiple chunking strategies · persistent index"
)

metric_cols = st.columns(3)
metric_cols[0].metric("Documents", stats["documents"])
metric_cols[1].metric("Chunks", stats["chunks"])
metric_cols[2].metric("Embedding dimension", stats["dim"])

# Render messages
for message in ss.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            render_sources(message["sources"])

if not has_docs:
    st.info(
        "No documents indexed yet. Upload files in the sidebar, or click **Ingest bundled sample docs** "
        "to try the app with the included samples."
    )

# Chat input
question = st.chat_input(
    "Ask a question about your documents…", disabled=not (client is not None and has_docs)
)

if question:
    history = [{"role": m["role"], "content": m["content"]} for m in ss.messages]
    ss.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            rag = get_rag(store, client, api_key, gen_model)
            with st.spinner("Retrieving…"):
                search_query = (
                    rag.condense_question(question, history) if (rewrite and history) else question
                )
                hits = rag.retrieve(
                    search_query,
                    top_k=top_k,
                    mode=mode,
                    alpha=alpha,
                    fusion=fusion,
                    mmr_lambda=mmr_lambda,
                )
            if search_query != question:
                st.caption(f"🔍 Searched for: *{search_query}*")
            answer = st.write_stream(rag.stream_answer(question, hits, history))
            if not isinstance(answer, str):
                answer = "".join(str(part) for part in answer)
            sources = [hit.to_dict(i) for i, hit in enumerate(hits, 1)]
            if sources:
                render_sources(sources)

            # Add assistant message
            assistant_msg = {"role": "assistant", "content": answer, "sources": sources}
            ss.messages.append(assistant_msg)

            # Auto-save conversation
            if UI_CFG.persist_conversations:
                if ss.current_conversation_id is None:
                    # Create new conversation with first user message as title
                    title = question[:50] + ("…" if len(question) > 50 else "")
                    ss.current_conversation_id = conv_store.create(title=title)
                    ss.conversation_title = title
                conv_store.save_messages(ss.current_conversation_id, ss.messages)

        except Exception as exc:
            st.error(f"Request failed: {friendly_error(exc)}")
            st.caption(
                "On the free tier this is often a rate limit (429) or an unavailable model name. "
                "Wait a minute, or set a lighter model such as gemini-2.5-flash-lite."
            )

# =============================================================================
# Footer: Export Options
# =============================================================================

if ss.messages:
    st.divider()
    with st.expander("📤 Export conversation"):
        col1, col2 = st.columns(2)
        with col1:
            json_data = export_conversation_json(ss.messages)
            st.download_button(
                "Download JSON",
                data=json_data,
                file_name=f"conversation_{int(time.time())}.json",
                mime="application/json",
            )
        with col2:
            md_data = export_conversation_markdown(ss.messages)
            st.download_button(
                "Download Markdown",
                data=md_data,
                file_name=f"conversation_{int(time.time())}.md",
                mime="text/markdown",
            )