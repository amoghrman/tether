"""Retrieval backends: BM25 (lexical) and Hybrid (BM25 + dense, optional)."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod

from rank_bm25 import BM25Okapi

from tether.types import Document

logger = logging.getLogger(__name__)


def _tokenize(text: str) -> list[str]:
    """Simple whitespace + lowercase tokenizer for BM25."""
    return text.lower().split()


class Retriever(ABC):
    """Abstract base class for all retrievers."""

    @abstractmethod
    def add_documents(self, docs: list[Document]) -> None:
        """Index a list of documents for later retrieval."""

    @abstractmethod
    def search(self, query: str, k: int = 5) -> list[tuple[Document, float]]:
        """Retrieve the top-k documents for a query.

        Returns:
            List of (document, score) tuples, sorted descending by score.
        """

    def __len__(self) -> int:
        return len(self._docs) if hasattr(self, "_docs") else 0


class BM25Retriever(Retriever):
    """Lexical BM25 retriever using rank_bm25.BM25Okapi.

    Pure lexical — no model downloads required.
    """

    def __init__(self) -> None:
        self._docs: list[Document] = []
        self._bm25: BM25Okapi | None = None

    def add_documents(self, docs: list[Document]) -> None:
        """Add documents and rebuild the BM25 index."""
        self._docs.extend(docs)
        if not self._docs:
            return
        tokenized = [_tokenize(d.text) for d in self._docs]
        self._bm25 = BM25Okapi(tokenized)
        logger.debug("BM25 index rebuilt with %d documents", len(self._docs))

    def search(self, query: str, k: int = 5) -> list[tuple[Document, float]]:
        """Return top-k documents ranked by BM25 score.

        Always returns up to k documents even when scores are zero or negative
        (common with small corpora where IDF values collapse).
        """
        if self._bm25 is None or not self._docs:
            return []
        tokens = _tokenize(query)
        scores = self._bm25.get_scores(tokens)
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
        return [(self._docs[idx], float(score)) for idx, score in ranked[:k]]


def _rrf_score(rank: int, k: int = 60) -> float:
    """Reciprocal Rank Fusion score for a document at position `rank` (0-indexed)."""
    return 1.0 / (k + rank + 1)


class HybridRetriever(Retriever):
    """Hybrid BM25 + dense retriever with Reciprocal Rank Fusion.

    Dense encoding uses sentence-transformers (all-MiniLM-L6-v2) if available.
    If sentence-transformers is not installed, falls back to BM25-only.
    """

    def __init__(self, dense_model: str = "all-MiniLM-L6-v2") -> None:
        self._dense_model_name = dense_model
        self._docs: list[Document] = []
        self._bm25: BM25Okapi | None = None
        self._embeddings: list | None = None  # numpy array after first build
        self._encoder = None  # loaded lazily on first use
        self._dense_available = True

    def _load_encoder(self) -> bool:
        """Lazy-load the sentence-transformers model. Returns False if unavailable."""
        if self._encoder is not None:
            return True
        if not self._dense_available:
            return False
        try:
            from sentence_transformers import SentenceTransformer

            logger.info("Loading dense encoder: %s", self._dense_model_name)
            self._encoder = SentenceTransformer(self._dense_model_name)
            return True
        except ImportError:
            logger.warning(
                "sentence-transformers not installed. Install with: pip install sentence-transformers. "
                "Falling back to BM25-only retrieval."
            )
            self._dense_available = False
            return False
        except Exception as e:
            logger.warning("Failed to load dense encoder: %s. Falling back to BM25.", e)
            self._dense_available = False
            return False

    def add_documents(self, docs: list[Document]) -> None:
        """Add documents and rebuild BM25 + dense indices."""
        self._docs.extend(docs)
        if not self._docs:
            return
        # Always rebuild BM25
        tokenized = [_tokenize(d.text) for d in self._docs]
        self._bm25 = BM25Okapi(tokenized)
        # Rebuild dense if encoder available
        if self._load_encoder():
            import numpy as np

            texts = [d.text for d in self._docs]
            self._embeddings = self._encoder.encode(texts, convert_to_numpy=True, show_progress_bar=False)
            logger.debug("Dense index built with %d embeddings", len(self._docs))
        logger.debug("Hybrid index rebuilt with %d documents", len(self._docs))

    def search(self, query: str, k: int = 5) -> list[tuple[Document, float]]:
        """Return top-k documents using RRF over BM25 and dense scores."""
        if not self._docs:
            return []

        # BM25 ranking
        bm25_ranked: list[int] = []
        if self._bm25 is not None:
            tokens = _tokenize(query)
            bm25_scores = self._bm25.get_scores(tokens)
            bm25_ranked = sorted(range(len(self._docs)), key=lambda i: bm25_scores[i], reverse=True)

        # Dense ranking (if available)
        dense_ranked: list[int] = []
        if self._encoder is not None and self._embeddings is not None:
            import numpy as np

            query_emb = self._encoder.encode([query], convert_to_numpy=True, show_progress_bar=False)
            # Cosine similarity
            norms = np.linalg.norm(self._embeddings, axis=1, keepdims=True)
            normed = self._embeddings / (norms + 1e-10)
            query_norm = query_emb / (np.linalg.norm(query_emb) + 1e-10)
            sims = normed @ query_norm.T  # shape: (n_docs, 1)
            dense_ranked = sorted(range(len(self._docs)), key=lambda i: float(sims[i]), reverse=True)

        # RRF fusion
        rrf: dict[int, float] = {}
        for rank, idx in enumerate(bm25_ranked):
            rrf[idx] = rrf.get(idx, 0.0) + _rrf_score(rank)
        for rank, idx in enumerate(dense_ranked):
            rrf[idx] = rrf.get(idx, 0.0) + _rrf_score(rank)

        if not rrf:
            return []

        sorted_idxs = sorted(rrf.keys(), key=lambda i: rrf[i], reverse=True)
        return [(self._docs[i], rrf[i]) for i in sorted_idxs[:k]]
