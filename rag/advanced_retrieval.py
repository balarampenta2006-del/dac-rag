"""Advanced retrieval: reranking (cross-encoder) and query expansion."""
from __future__ import annotations

import logging
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .config import Config, RetrievalSettings, Settings
from .retrieval import Hit, HybridRetriever

log = logging.getLogger(__name__)


# =============================================================================
# Reranker Interface
# =============================================================================

class BaseReranker(ABC):
    """Abstract base class for rerankers."""

    @abstractmethod
    def rerank(self, query: str, hits: list[Hit], top_k: int) -> list[Hit]:
        """Rerank hits based on relevance to query."""
        pass


class CrossEncoderReranker(BaseReranker):
    """Cross-encoder reranker using sentence-transformers."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model_name = model_name
        self._model = None

    def _load_model(self):
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
                self._model = CrossEncoder(self.model_name)
                log.info(f"Loaded cross-encoder model: {self.model_name}")
            except ImportError:
                raise ValueError(
                    "sentence-transformers required for cross-encoder reranking. "
                    "Install with: pip install sentence-transformers"
                )

    def rerank(self, query: str, hits: list[Hit], top_k: int) -> list[Hit]:
        if not hits:
            return []

        self._load_model()

        # Prepare pairs for cross-encoder
        pairs = [(query, hit.chunk.text) for hit in hits]

        # Get scores
        scores = self._model.predict(pairs)

        # Combine with original hits
        scored_hits = list(zip(hits, scores))
        scored_hits.sort(key=lambda x: x[1], reverse=True)

        # Return top_k with updated scores
        reranked = []
        for rank, (hit, score) in enumerate(scored_hits[:top_k], 1):
            # Create new hit with rerank score
            new_hit = Hit(
                chunk=hit.chunk,
                score=float(score),
                dense_score=hit.dense_score,
                dense_rank=hit.dense_rank,
                bm25_score=hit.bm25_score,
                bm25_rank=hit.bm25_rank,
            )
            # Store original rank for reference
            new_hit.rerank_rank = rank
            reranked.append(new_hit)

        return reranked


class CohereReranker(BaseReranker):
    """Cohere reranker API."""

    def __init__(self, model: str = "rerank-v3.5", api_key: Optional[str] = None):
        self.model = model
        self.api_key = api_key
        self._client = None

    def _load_client(self):
        if self._client is None:
            try:
                import cohere
                self._client = cohere.Client(self.api_key)
            except ImportError:
                raise ValueError(
                    "cohere required for Cohere reranking. "
                    "Install with: pip install cohere"
                )

    def rerank(self, query: str, hits: list[Hit], top_k: int) -> list[Hit]:
        if not hits:
            return []

        self._load_client()

        documents = [hit.chunk.text for hit in hits]
        response = self._client.rerank(
            model=self.model,
            query=query,
            documents=documents,
            top_n=top_k,
        )

        reranked = []
        for result in response.results:
            hit = hits[result.index]
            new_hit = Hit(
                chunk=hit.chunk,
                score=result.relevance_score,
                dense_score=hit.dense_score,
                dense_rank=hit.dense_rank,
                bm25_score=hit.bm25_score,
                bm25_rank=hit.bm25_rank,
            )
            new_hit.rerank_rank = result.index + 1
            reranked.append(new_hit)

        return reranked


# =============================================================================
# Query Expansion
# =============================================================================

class BaseQueryExpander(ABC):
    """Abstract base class for query expansion."""

    @abstractmethod
    def expand(self, query: str, num_queries: int) -> list[str]:
        """Expand query into multiple queries."""
        pass


class HyDEQueryExpander(BaseQueryExpander):
    """Hypothetical Document Embeddings (HyDE) query expansion.

    Generates a hypothetical answer to the query, then uses it for retrieval.
    """

    def __init__(self, client):
        self.client = client

    def expand(self, query: str, num_queries: int = 3) -> list[str]:
        # HyDE typically generates 1 hypothetical document, but we can vary
        # the prompt to generate multiple perspectives
        prompts = [
            f"Write a detailed passage that answers this question: {query}",
            f"Write a technical explanation for: {query}",
            f"Write a simple summary answering: {query}",
        ]

        expanded = [query]  # Always include original query
        for prompt in prompts[:num_queries - 1]:
            try:
                hypo = self.client.generate(prompt, system="You are a helpful assistant that writes informative passages.")
                if hypo and len(hypo) > 20:
                    expanded.append(hypo)
            except Exception as e:
                log.warning(f"HyDE generation failed: {e}")

        return expanded[:num_queries]


class LLMRewriteExpander(BaseQueryExpander):
    """LLM-based query rewriting for expansion."""

    def __init__(self, client):
        self.client = client

    def expand(self, query: str, num_queries: int = 3) -> list[str]:
        prompt = f"""Generate {num_queries} diverse search queries that would help find relevant information for this question:
        
Question: {query}

Output format: One query per line, no numbering."""

        try:
            response = self.client.generate(prompt, system="You are a search query optimization expert.")
            queries = [q.strip() for q in response.split("\n") if q.strip()]
            # Ensure original query is included
            if query not in queries:
                queries.insert(0, query)
            return queries[:num_queries]
        except Exception as e:
            log.warning(f"LLM rewrite failed: {e}")
            return [query]


class SynonymExpander(BaseQueryExpander):
    """Simple synonym-based query expansion using WordNet."""

    def __init__(self):
        self._wn = None

    def _load_wordnet(self):
        if self._wn is None:
            try:
                import nltk
                from nltk.corpus import wordnet
                # Download if needed
                try:
                    wordnet.synsets("test")
                except LookupError:
                    nltk.download("wordnet", quiet=True)
                    nltk.download("omw-1.4", quiet=True)
                self._wn = wordnet
            except ImportError:
                raise ValueError("nltk required for synonym expansion. Install with: pip install nltk")

    def expand(self, query: str, num_queries: int = 3) -> list[str]:
        self._load_wordnet()
        if self._wn is None:
            return [query]

        tokens = query.split()
        expanded_terms = set(tokens)

        for token in tokens:
            synsets = self._wn.synsets(token)
            for syn in synsets[:2]:  # Limit synsets per token
                for lemma in syn.lemmas()[:3]:  # Limit lemmas per synset
                    name = lemma.name().replace("_", " ")
                    if name.lower() != token.lower():
                        expanded_terms.add(name)

        # Build expanded query
        expanded_query = " ".join(list(expanded_terms)[:50])  # Limit length
        return [query, expanded_query][:num_queries]


# =============================================================================
# Enhanced Hybrid Retriever with Reranking & Query Expansion
# =============================================================================

@dataclass
class EnhancedRetriever:
    """HybridRetriever with optional reranking and query expansion."""

    base_retriever: HybridRetriever
    settings: RetrievalSettings
    client: Optional[object] = None  # For query expansion
    _reranker: Optional[BaseReranker] = None

    def __post_init__(self):
        self._init_reranker()

    def _init_reranker(self):
        if self.settings.rerank.enabled:
            if "cross-encoder" in self.settings.rerank.model:
                self._reranker = CrossEncoderReranker(self.settings.rerank.model)
            elif "cohere" in self.settings.rerank.model or "rerank" in self.settings.rerank.model:
                self._reranker = CohereReranker(self.settings.rerank.model)
            else:
                log.warning(f"Unknown reranker model: {self.settings.rerank.model}")

    def _get_expander(self) -> Optional[BaseQueryExpander]:
        if not self.settings.query_expansion.enabled or self.client is None:
            return None

        method = self.settings.query_expansion.method
        if method == "hyde":
            return HyDEQueryExpander(self.client)
        elif method == "llm_rewrite":
            return LLMRewriteExpander(self.client)
        elif method == "synonyms":
            return SynonymExpander()
        return None

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        alpha: Optional[float] = None,
        fusion: Optional[str] = None,
        mode: Optional[str] = None,
        mmr_lambda: Optional[float] = None,
    ) -> list[Hit]:
        """Enhanced retrieve with query expansion and reranking."""
        top_k = top_k or self.base_retriever.s.top_k
        fetch_k = top_k * max(1, self.base_retriever.s.candidate_multiplier)

        # Query expansion
        expander = self._get_expander()
        if expander:
            queries = expander.expand(query, self.settings.query_expansion.num_queries)
            log.debug(f"Expanded query into {len(queries)} queries: {queries}")

            # Retrieve for each expanded query and merge
            all_hits: dict[int, Hit] = {}  # chunk_id -> best Hit
            for q in queries:
                hits = self.base_retriever.retrieve(
                    q,
                    top_k=fetch_k,
                    alpha=alpha,
                    fusion=fusion,
                    mode=mode,
                    mmr_lambda=mmr_lambda,
                )
                for hit in hits:
                    cid = hit.chunk.id
                    if cid not in all_hits or hit.score > all_hits[cid].score:
                        all_hits[cid] = hit

            merged_hits = list(all_hits.values())
            merged_hits.sort(key=lambda h: h.score, reverse=True)
            hits = merged_hits[:fetch_k]
        else:
            hits = self.base_retriever.retrieve(
                query,
                top_k=fetch_k,
                alpha=alpha,
                fusion=fusion,
                mode=mode,
                mmr_lambda=mmr_lambda,
            )

        # Reranking
        if self._reranker and self.settings.rerank.enabled:
            hits = self._reranker.rerank(query, hits, self.settings.rerank.top_k)
            # Filter by threshold
            if self.settings.rerank.threshold > 0:
                hits = [h for h in hits if h.score >= self.settings.rerank.threshold]

        return hits[:top_k]


def create_enhanced_retriever(
    store,
    client,
    settings: Settings,
    config: Optional[Config] = None,
) -> EnhancedRetriever:
    """Factory to create enhanced retriever from settings."""
    base = HybridRetriever(store, client, settings)
    retrieval_settings = config.retrieval if config else None
    if retrieval_settings is None:
        # Convert Settings to RetrievalSettings
        from rag.config import RetrievalSettings, RerankSettings, QueryExpansionSettings
        retrieval_settings = RetrievalSettings(
            mode=settings.mode,
            top_k=settings.top_k,
            candidate_multiplier=settings.candidate_multiplier,
            alpha=settings.alpha,
            fusion=settings.fusion,
            rrf_k=settings.rrf_k,
            mmr_lambda=settings.mmr_lambda,
            rerank=RerankSettings(),
            query_expansion=QueryExpansionSettings(),
        )
    return EnhancedRetriever(base, retrieval_settings, client)


__all__ = [
    "BaseReranker",
    "CrossEncoderReranker",
    "CohereReranker",
    "BaseQueryExpander",
    "HyDEQueryExpander",
    "LLMRewriteExpander",
    "SynonymExpander",
    "EnhancedRetriever",
    "create_enhanced_retriever",
]