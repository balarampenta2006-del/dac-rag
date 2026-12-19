"""Gemini + FAISS Hybrid RAG — core package."""

from .config import Config, Settings, get_config, get_settings, reset_config, BASE_DIR
from .loaders import SUPPORTED_EXTENSIONS, Segment, load_file, load_directory
from .chunking import CHUNKER_NAMES, Piece, make_chunker, chunking_signature
from .gemini_client import GeminiClient
from .async_client import AsyncGeminiClient, CachedAsyncGeminiClient, EmbeddingCache, get_embedding_cache
from .store import VectorStore, Chunk
from .retrieval import HybridRetriever, Hit, RETRIEVAL_MODES, FUSION_METHODS
from .pipeline import IngestionPipeline, RAGPipeline, IngestResult
from .evaluation import GoldenItem, ModeResult, load_golden, evaluate_retrieval, first_hit_rank
from .errors import friendly_error
from .advanced_retrieval import (
    BaseReranker,
    CrossEncoderReranker,
    CohereReranker,
    BaseQueryExpander,
    HyDEQueryExpander,
    LLMRewriteExpander,
    SynonymExpander,
    EnhancedRetriever,
    create_enhanced_retriever,
)

__version__ = "2.0.0"

__all__ = [
    # Config
    "Config",
    "Settings",
    "get_config",
    "get_settings",
    "reset_config",
    "BASE_DIR",
    # Loaders
    "SUPPORTED_EXTENSIONS",
    "Segment",
    "load_file",
    "load_directory",
    # Chunking
    "CHUNKER_NAMES",
    "Piece",
    "make_chunker",
    "chunking_signature",
    # Clients
    "GeminiClient",
    "AsyncGeminiClient",
    "CachedAsyncGeminiClient",
    "EmbeddingCache",
    "get_embedding_cache",
    # Store
    "VectorStore",
    "Chunk",
    # Retrieval
    "HybridRetriever",
    "Hit",
    "RETRIEVAL_MODES",
    "FUSION_METHODS",
    # Advanced Retrieval
    "BaseReranker",
    "CrossEncoderReranker",
    "CohereReranker",
    "BaseQueryExpander",
    "HyDEQueryExpander",
    "LLMRewriteExpander",
    "SynonymExpander",
    "EnhancedRetriever",
    "create_enhanced_retriever",
    # Pipeline
    "IngestionPipeline",
    "RAGPipeline",
    "IngestResult",
    # Evaluation
    "GoldenItem",
    "ModeResult",
    "load_golden",
    "evaluate_retrieval",
    "first_hit_rank",
    # Errors
    "friendly_error",
]