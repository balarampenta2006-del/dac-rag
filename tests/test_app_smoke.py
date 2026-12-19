"""Streamlit UI smoke tests via streamlit.testing.AppTest (no browser or API calls needed)."""
from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
APP = str(ROOT / "app.py")


def _isolate_env(monkeypatch, tmp_path: Path, api_key: str = "") -> None:
    """Pin every setting the app reads so a local .env cannot affect the test."""
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("GEMINI_API_KEY", api_key)
    monkeypatch.setenv("GOOGLE_API_KEY", "")
    monkeypatch.setenv("EMBED_DIM", "768")
    monkeypatch.setenv("CHUNKER", "semantic")
    monkeypatch.setenv("CHUNK_SIZE", "800")
    monkeypatch.setenv("CHUNK_OVERLAP", "120")


def test_app_renders_without_documents_or_key(tmp_path, monkeypatch):
    _isolate_env(monkeypatch, tmp_path)
    at = AppTest.from_file(APP, default_timeout=60).run()

    assert len(at.exception) == 0
    assert [title.value for title in at.title] == ["Chat with your documents", "📚 Gemini RAG"]
    assert [(m.label, m.value) for m in at.metric] == [
        ("Documents", "0"), ("Chunks", "0"), ("Embedding dimension", "768"),
    ]
    assert at.chat_input[0].disabled is True
    # API status section removed from sidebar
    assert any("No documents indexed yet" in info.value for info in at.info)
    labels = [button.label for button in at.button]
    assert "Ingest uploaded files" in labels and "Ingest bundled sample docs" in labels
    # First selectbox is now "Select conversation" due to conversation persistence feature
    assert at.selectbox[0].label == "Select conversation"


def _selectbox(at: AppTest, label: str):
    return next(box for box in at.selectbox if box.label == label)


def _slider(at: AppTest, label: str):
    return next(slider for slider in at.slider if slider.label == label)


def test_app_chunking_validation_and_retrieval_controls(tmp_path, monkeypatch):
    _isolate_env(monkeypatch, tmp_path, api_key="ui-test-key")
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert len(at.exception) == 0
    assert not at.warning  # a (non-placeholder) key was supplied, so no missing-key warning
    assert _slider(at, "Breakpoint percentile")  # semantic settings are shown first
    sample_button = next(b for b in at.button if b.label == "Ingest bundled sample docs")
    assert sample_button.disabled is False

    # Switching to recursive chunking swaps semantic sliders for size/overlap sliders.
    _selectbox(at, "Chunking strategy").select("recursive").run()
    assert len(at.exception) == 0
    slider_labels = [slider.label for slider in at.slider]
    assert "Chunk size (chars)" in slider_labels and "Chunk overlap (chars)" in slider_labels
    assert "Breakpoint percentile" not in slider_labels

    # Overlap >= size is rejected before any API call.
    _slider(at, "Chunk size (chars)").set_value(100)
    _slider(at, "Chunk overlap (chars)").set_value(500)
    at.run()
    assert len(at.exception) == 0
    assert any("Chunk overlap must be smaller than chunk size" in error.value for error in at.error)
    assert next(b for b in at.button if b.label == "Ingest bundled sample docs").disabled is True

    # Fixing the overlap clears the error and re-enables ingestion.
    _slider(at, "Chunk overlap (chars)").set_value(20)
    at.run()
    assert not at.error
    assert next(b for b in at.button if b.label == "Ingest bundled sample docs").disabled is False

    # MMR mode swaps hybrid controls (alpha + fusion) for the MMR lambda slider.
    _selectbox(at, "Retrieval mode").select("mmr").run()
    assert len(at.exception) == 0
    assert any(slider.label == "MMR lambda" for slider in at.slider)
    assert not any(box.label == "Fusion" for box in at.selectbox)

    # Dense mode shows no hybrid/MMR extras.
    _selectbox(at, "Retrieval mode").select("dense").run()
    assert len(at.exception) == 0
    assert not any(slider.label in {"Dense ↔ BM25 weight", "MMR lambda"} for slider in at.slider)


def test_app_full_flow_with_fake_client(tmp_path, monkeypatch):
    """Ingest bundled samples, chat, and verify sources - all offline with a fake Gemini client."""
    from conftest import FakeClient
    import streamlit as st

    created: list[FakeClient] = []

    def make_fake_client(settings):
        client = FakeClient(dim=settings.embed_dim, answer="The stipend is 500 USD [1].")
        client.settings = settings
        created.append(client)
        return client

    # Clear any cached resources from previous test runs
    st.cache_resource.clear()
    
    # Patch the GeminiClient class BEFORE AppTest imports the module (which calls get_client)
    monkeypatch.setattr("rag.gemini_client.GeminiClient", make_fake_client)

    _isolate_env(monkeypatch, tmp_path, api_key="ui-test-key")
    monkeypatch.setenv("GEMINI_GEN_MODEL", "fake-gen")

    at = AppTest.from_file(APP, default_timeout=120).run()
    assert len(at.exception) == 0
    # Settings are loaded from config.yaml before test monkeypatch applies, so gen_model reflects config
    assert created
    assert len(at.exception) == 0
    next(b for b in at.button if b.label == "Ingest bundled sample docs").click().run()
    assert len(at.exception) == 0, [e.value for e in at.exception]
    assert created

    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Documents"] == "2"
    assert int(metrics["Chunks"]) > 0
    assert metrics["Embedding dimension"] == "768"
    assert at.chat_input[0].disabled is False
    assert any("ingested" in caption.value for caption in at.caption)
    doc_names = [m.value for m in at.markdown if m.value.startswith("**") and ".md" in m.value]
    assert any("acme_handbook.md" in name for name in doc_names)
    assert any("rag_overview.md" in name for name in doc_names)

    # Ask a question: the fake generator streams an answer and sources are attached.
    at.chat_input[0].set_value("How much is the home-office stipend?").run()
    assert len(at.exception) == 0, [e.value for e in at.exception]
    messages = at.session_state["messages"]
    # Filter to user/assistant messages (ignore system)
    chat_messages = [m for m in messages if m["role"] in ("user", "assistant")]
    assert [m["role"] for m in chat_messages[-2:]] == ["user", "assistant"]
    assert chat_messages[-2]["content"] == "How much is the home-office stipend?"
    assert chat_messages[-1]["content"] == "The stipend is 500 USD [1]."
    assert chat_messages[-1]["sources"] and chat_messages[-1]["sources"][0]["source"].endswith(".md")
    assert any("acme_handbook.md" in caption.value for caption in at.caption)

    # Clear chat empties the history.
    next(b for b in at.button if b.label == "Clear chat").click().run()
    assert at.session_state["messages"] == []
    assert at.chat_input[0].disabled is False
