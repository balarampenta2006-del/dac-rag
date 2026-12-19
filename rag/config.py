"""Configuration system: YAML + environment variables with Pydantic validation.

Priority: CLI args > environment variables > config.yaml > config.local.yaml > defaults.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Optional

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator


# =============================================================================
# Constants (backward compatible)
# =============================================================================

BASE_DIR = Path(__file__).resolve().parent.parent


# =============================================================================
# Pydantic Models for Each Section
# =============================================================================

class GeminiSettings(BaseModel):
    api_key: str = ""
    gen_model: str = "gemini-3.5-flash-lite"
    embed_model: str = "gemini-embedding-001"
    embed_dim: int = 768
    embed_batch_size: int = 32
    embed_min_interval: float = 0.7
    max_retries: int = 6

    @field_validator("embed_dim")
    @classmethod
    def validate_embed_dim(cls, v: int) -> int:
        if not 128 <= v <= 3072:
            raise ValueError("embed_dim must be between 128 and 3072")
        return v

    @field_validator("embed_batch_size")
    @classmethod
    def validate_batch_size(cls, v: int) -> int:
        if not 1 <= v <= 100:
            raise ValueError("embed_batch_size must be between 1 and 100")
        return v


class StorageSettings(BaseModel):
    data_dir: str = "./data"
    index_dir: str = "index"
    uploads_dir: str = "uploads"
    golden_path: str = "golden.json"

    @property
    def data_path(self) -> Path:
        path = Path(self.data_dir)
        if not path.is_absolute():
            project_root = Path(__file__).resolve().parent.parent
            path = (project_root / path).resolve()
        return path

    @property
    def index_path(self) -> Path:
        return self.data_path / self.index_dir

    @property
    def uploads_path(self) -> Path:
        return self.data_path / self.uploads_dir

    @property
    def golden_full_path(self) -> Path:
        return self.data_path / self.golden_path


class ChunkingSettings(BaseModel):
    strategy: Literal["semantic", "recursive", "markdown", "fixed"] = "semantic"
    breakpoint_percentile: float = 90.0
    buffer_size: int = 1
    min_chunk_chars: int = 300
    max_chunk_chars: int = 1800
    overlap_sentences: int = 1
    chunk_size: int = 800
    chunk_overlap: int = 120

    @field_validator("breakpoint_percentile")
    @classmethod
    def validate_percentile(cls, v: float) -> float:
        if not 0 < v <= 100:
            raise ValueError("breakpoint_percentile must be in (0, 100]")
        return v

    @field_validator("chunk_size", "min_chunk_chars", "max_chunk_chars")
    @classmethod
    def validate_positive(cls, v: int) -> int:
        if v <= 0:
            raise ValueError("must be positive")
        return v

    @field_validator("chunk_overlap", "overlap_sentences")
    @classmethod
    def validate_non_negative(cls, v: int) -> int:
        if v < 0:
            raise ValueError("must be >= 0")
        return v

    @model_validator(mode="after")
    def validate_sizes(self) -> "ChunkingSettings":
        if self.max_chunk_chars < self.min_chunk_chars:
            raise ValueError("max_chunk_chars must be >= min_chunk_chars")
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be < chunk_size")
        return self


class RerankSettings(BaseModel):
    enabled: bool = False
    model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    top_k: int = 20
    threshold: float = 0.0


class QueryExpansionSettings(BaseModel):
    enabled: bool = False
    method: Literal["hyde", "llm_rewrite", "synonyms"] = "hyde"
    num_queries: int = 3


class RetrievalSettings(BaseModel):
    mode: Literal["hybrid", "dense", "bm25", "mmr"] = "hybrid"
    top_k: int = 5
    candidate_multiplier: int = 4
    alpha: float = 0.5
    fusion: Literal["rrf", "weighted"] = "rrf"
    rrf_k: int = 60
    mmr_lambda: float = 0.5
    rerank: RerankSettings = Field(default_factory=RerankSettings)
    query_expansion: QueryExpansionSettings = Field(default_factory=QueryExpansionSettings)

    @field_validator("alpha", "mmr_lambda")
    @classmethod
    def validate_0_1(cls, v: float) -> float:
        if not 0.0 <= v <= 1.0:
            raise ValueError("must be between 0.0 and 1.0")
        return v

    @field_validator("top_k", "candidate_multiplier", "rrf_k")
    @classmethod
    def validate_positive(cls, v: int) -> int:
        if v <= 0:
            raise ValueError("must be positive")
        return v


class GenerationSettings(BaseModel):
    system_prompt: str = (
        "You are a precise assistant that answers questions using ONLY the provided context excerpts.\n"
        "- Cite the excerpts you use inline like [1], [2].\n"
        "- If the context does not contain the answer, say you could not find it in the documents; "
        "do not guess or use outside knowledge.\n"
        "- Be concise and well-structured. Use Markdown where it helps."
    )
    rewrite_followups: bool = True
    verify_citations: bool = False
    temperature: float = 0.0


class EvaluationSettings(BaseModel):
    k: int = 4
    modes: list[str] = ["dense", "bm25", "hybrid", "mmr"]
    extended_metrics: bool = False
    judge_model: str = "gemini-3.5-flash-lite"


class UISettings(BaseModel):
    page_title: str = "Gemini RAG"
    page_icon: str = "📚"
    layout: Literal["wide", "centered"] = "wide"
    persist_conversations: bool = True
    conversations_db: str = "./data/conversations.db"
    max_history_messages: int = 6


class EmbeddingCacheSettings(BaseModel):
    enabled: bool = True
    path: str = "./data/embedding_cache.db"
    max_entries: int = 10000


class QueryCacheSettings(BaseModel):
    enabled: bool = True
    path: str = "./data/query_cache.db"
    max_entries: int = 5000


class CacheSettings(BaseModel):
    embeddings: EmbeddingCacheSettings = Field(default_factory=EmbeddingCacheSettings)
    queries: QueryCacheSettings = Field(default_factory=QueryCacheSettings)


class LoggingSettings(BaseModel):
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    format: Literal["json", "text"] = "json"
    file: str = ""


class MetricsSettings(BaseModel):
    enabled: bool = False
    port: int = 9090
    path: str = "/metrics"


class HealthSettings(BaseModel):
    enabled: bool = True
    path: str = "/healthz"


class TracingSettings(BaseModel):
    enabled: bool = False
    endpoint: str = ""


class ObservabilitySettings(BaseModel):
    logging: LoggingSettings = Field(default_factory=LoggingSettings)
    metrics: MetricsSettings = Field(default_factory=MetricsSettings)
    health: HealthSettings = Field(default_factory=HealthSettings)
    tracing: TracingSettings = Field(default_factory=TracingSettings)


# =============================================================================
# Root Config Model
# =============================================================================

class Config(BaseModel):
    """Root configuration loaded from YAML + env vars."""

    gemini: GeminiSettings = Field(default_factory=GeminiSettings)
    storage: StorageSettings = Field(default_factory=StorageSettings)
    chunking: ChunkingSettings = Field(default_factory=ChunkingSettings)
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)
    generation: GenerationSettings = Field(default_factory=GenerationSettings)
    evaluation: EvaluationSettings = Field(default_factory=EvaluationSettings)
    ui: UISettings = Field(default_factory=UISettings)
    cache: CacheSettings = Field(default_factory=CacheSettings)
    observability: ObservabilitySettings = Field(default_factory=ObservabilitySettings)

    _config_path: Optional[Path] = None

    @classmethod
    def load(cls, config_path: Optional[str | Path] = None) -> "Config":
        search_paths = []
        if config_path:
            search_paths.append(Path(config_path))
        else:
            project_root = Path(__file__).resolve().parent.parent
            search_paths.extend([
                project_root / "config.yaml",
                project_root / "config.local.yaml",
            ])

        yaml_data: dict[str, Any] = {}
        for path in search_paths:
            if path.exists():
                with open(path, "r", encoding="utf-8") as f:
                    loaded = yaml.safe_load(f) or {}
                    yaml_data = cls._deep_merge(yaml_data, loaded)

        # Apply environment variable overrides
        yaml_data = cls._apply_env_overrides(yaml_data)

        instance = cls(**yaml_data)
        instance._config_path = search_paths[0] if search_paths else None
        return instance

    @staticmethod
    def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
        result = base.copy()
        for key, value in override.items():
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                result[key] = Config._deep_merge(result[key], value)
            else:
                result[key] = value
        return result

    @staticmethod
    def _apply_env_overrides(data: dict[str, Any]) -> dict[str, Any]:
        """Apply environment variable overrides with RAG_ prefix and __ delimiter.
        Also supports legacy env vars without prefix for backward compatibility.
        """
        # Mapping of legacy env vars to config paths
        legacy_mapping = {
            "GEMINI_API_KEY": "gemini.api_key",
            "GOOGLE_API_KEY": "gemini.api_key",
            "GEMINI_EMBED_MODEL": "gemini.embed_model",
            "GEMINI_GEN_MODEL": "gemini.gen_model",
            "EMBED_DIM": "gemini.embed_dim",
            "EMBED_BATCH_SIZE": "gemini.embed_batch_size",
            "EMBED_MIN_INTERVAL": "gemini.embed_min_interval",
            "DATA_DIR": "storage.data_dir",
            "CHUNKER": "chunking.strategy",
            "CHUNK_SIZE": "chunking.chunk_size",
            "CHUNK_OVERLAP": "chunking.chunk_overlap",
            "BREAKPOINT_PERCENTILE": "chunking.breakpoint_percentile",
            "BUFFER_SIZE": "chunking.buffer_size",
            "MIN_CHUNK_CHARS": "chunking.min_chunk_chars",
            "MAX_CHUNK_CHARS": "chunking.max_chunk_chars",
            "OVERLAP_SENTENCES": "chunking.overlap_sentences",
        }

        # Track which config paths were set by RAG_ prefix
        rag_set_paths: set[str] = set()

        # Apply RAG_ prefixed vars
        prefix = "RAG_"
        for env_key, env_value in os.environ.items():
            if env_key.startswith(prefix):
                path = env_key[len(prefix):].lower().split("__")
                if not path:
                    continue
                target = data
                for part in path[:-1]:
                    if part not in target:
                        target[part] = {}
                    target = target[part]
                target[path[-1]] = Config._convert_env_value(env_value)
                # Track the path (convert to legacy format for comparison)
                rag_path = ".".join(path)
                rag_set_paths.add(rag_path)

        # Apply legacy vars (only if not already set by RAG_ prefix)
        for env_key, config_path in legacy_mapping.items():
            env_value = os.environ.get(env_key)
            if env_value is None:
                continue
            # Check if already set via RAG_ prefix
            if config_path in rag_set_paths:
                continue  # Already set by RAG_ prefix
            # Apply legacy value
            target = data
            for part in config_path.split(".")[:-1]:
                if part not in target:
                    target[part] = {}
                target = target[part]
            target[config_path.split(".")[-1]] = Config._convert_env_value(env_value)

        return data

    @staticmethod
    def _convert_env_value(value: str) -> Any:
        """Convert environment string to appropriate Python type."""
        # Boolean
        if value.lower() in ("true", "false"):
            return value.lower() == "true"
        # Integer
        try:
            return int(value)
        except ValueError:
            pass
        # Float
        try:
            return float(value)
        except ValueError:
            pass
        # String
        return value


# =============================================================================
# Backward-Compatible Settings Dataclass (for existing code)
# =============================================================================

@dataclass(frozen=True)
class Settings:
    """Frozen dataclass matching the original Settings interface."""
    api_key: str = ""
    embed_model: str = "gemini-embedding-001"
    gen_model: str = "gemini-3.5-flash-lite"
    embed_dim: int = 768
    embed_batch_size: int = 32
    embed_min_interval: float = 0.7
    max_retries: int = 6
    data_dir: Path = Path("./data")
    chunker: str = "semantic"
    breakpoint_percentile: float = 90.0
    buffer_size: int = 1
    min_chunk_chars: int = 300
    max_chunk_chars: int = 1800
    overlap_sentences: int = 1
    chunk_size: int = 800
    chunk_overlap: int = 120
    top_k: int = 5
    mode: str = "hybrid"
    fusion: str = "rrf"
    alpha: float = 0.5
    rrf_k: int = 60
    candidate_multiplier: int = 4
    mmr_lambda: float = 0.5
    index_dir: Path = Path("./data/index")
    uploads_dir: Path = Path("./data/uploads")
    golden_path: Path = Path("./data/golden.json")
    cache: Any = None  # CacheSettings from Config

    @classmethod
    def from_config(cls, config: Config) -> "Settings":
        storage = config.storage
        chunking = config.chunking
        retrieval = config.retrieval
        gemini = config.gemini

        return cls(
            api_key=gemini.api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "",
            embed_model=gemini.embed_model,
            gen_model=gemini.gen_model,
            embed_dim=gemini.embed_dim,
            embed_batch_size=gemini.embed_batch_size,
            embed_min_interval=gemini.embed_min_interval,
            max_retries=gemini.max_retries,
            data_dir=storage.data_path,
            chunker=chunking.strategy,
            breakpoint_percentile=chunking.breakpoint_percentile,
            buffer_size=chunking.buffer_size,
            min_chunk_chars=chunking.min_chunk_chars,
            max_chunk_chars=chunking.max_chunk_chars,
            overlap_sentences=chunking.overlap_sentences,
            chunk_size=chunking.chunk_size,
            chunk_overlap=chunking.chunk_overlap,
            top_k=retrieval.top_k,
            mode=retrieval.mode,
            fusion=retrieval.fusion,
            alpha=retrieval.alpha,
            rrf_k=retrieval.rrf_k,
            candidate_multiplier=retrieval.candidate_multiplier,
            mmr_lambda=retrieval.mmr_lambda,
            cache=config.cache,
        )

    @classmethod
    def from_env(cls) -> "Settings":
        project_root = Path(__file__).resolve().parent.parent
        data_dir = Path(os.getenv("DATA_DIR") or str(project_root / "data"))
        if not data_dir.is_absolute():
            data_dir = (project_root / data_dir).resolve()

        return cls(
            api_key=os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "",
            embed_model=os.getenv("GEMINI_EMBED_MODEL") or cls.embed_model,
            gen_model=os.getenv("GEMINI_GEN_MODEL") or cls.gen_model,
            embed_dim=int(os.getenv("EMBED_DIM", str(cls.embed_dim))),
            embed_batch_size=int(os.getenv("EMBED_BATCH_SIZE", str(cls.embed_batch_size))),
            embed_min_interval=float(os.getenv("EMBED_MIN_INTERVAL", str(cls.embed_min_interval))),
            data_dir=data_dir,
            chunker=(os.getenv("CHUNKER") or cls.chunker).lower(),
            chunk_size=int(os.getenv("CHUNK_SIZE", str(cls.chunk_size))),
            chunk_overlap=int(os.getenv("CHUNK_OVERLAP", str(cls.chunk_overlap))),
        )

    def __post_init__(self) -> None:
        object.__setattr__(self, "data_dir", Path(self.data_dir))
        object.__setattr__(self, "index_dir", self.data_dir / "index")
        object.__setattr__(self, "uploads_dir", self.data_dir / "uploads")
        object.__setattr__(self, "golden_path", self.data_dir / "golden.json")


# =============================================================================
# Global Config Instance (lazy loaded)
# =============================================================================

_config: Optional[Config] = None


def get_config(config_path: Optional[str | Path] = None) -> Config:
    global _config
    if _config is None:
        _config = Config.load(config_path)
    return _config


def reset_config() -> None:
    global _config
    _config = None


def get_settings(config_path: Optional[str | Path] = None) -> Settings:
    return Settings.from_config(get_config(config_path))


__all__ = [
    "Config",
    "Settings",
    "get_config",
    "get_settings",
    "reset_config",
    "BASE_DIR",
    "GeminiSettings",
    "StorageSettings",
    "ChunkingSettings",
    "RetrievalSettings",
    "GenerationSettings",
    "EvaluationSettings",
    "UISettings",
    "CacheSettings",
    "ObservabilitySettings",
]