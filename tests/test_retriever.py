"""Tests for BM25Retriever and HybridRetriever."""

import pytest

from tether.retriever import BM25Retriever, HybridRetriever
from tether.types import Document


@pytest.fixture
def sample_docs():
    return [
        Document(id="d1", text="The Eiffel Tower is located in Paris, France.", source="wiki"),
        Document(id="d2", text="Mount Everest is the tallest mountain on Earth.", source="wiki"),
        Document(id="d3", text="Water is composed of hydrogen and oxygen molecules.", source="science"),
        Document(id="d4", text="Shakespeare wrote Hamlet in the early 1600s.", source="lit"),
        Document(id="d5", text="The speed of light is approximately 299,792 kilometers per second.", source="physics"),
    ]


class TestBM25Retriever:
    def test_add_and_search(self, sample_docs):
        r = BM25Retriever()
        r.add_documents(sample_docs)
        results = r.search("Eiffel Tower Paris", k=3)
        assert len(results) >= 1
        top_doc, top_score = results[0]
        assert top_doc.id == "d1"
        assert top_score > 0

    def test_search_empty_index(self):
        r = BM25Retriever()
        results = r.search("anything", k=3)
        assert results == []

    def test_k_limits_results(self, sample_docs):
        r = BM25Retriever()
        r.add_documents(sample_docs)
        results = r.search("mountain water science", k=2)
        assert len(results) <= 2

    def test_incremental_add(self, sample_docs):
        r = BM25Retriever()
        r.add_documents(sample_docs[:2])
        r.add_documents(sample_docs[2:])
        results = r.search("Shakespeare Hamlet", k=1)
        assert results[0][0].id == "d4"

    def test_always_returns_results_even_for_unrelated_query(self, sample_docs):
        r = BM25Retriever()
        r.add_documents(sample_docs)
        # BM25 always returns top-k even with zero/negative scores (small corpus behaviour)
        results = r.search("zzzzxxxxxnonexistent", k=5)
        assert len(results) == 5  # returns all 5 docs
        assert all(isinstance(score, float) for _, score in results)

    def test_scores_are_floats(self, sample_docs):
        r = BM25Retriever()
        r.add_documents(sample_docs)
        results = r.search("oxygen hydrogen water", k=3)
        for doc, score in results:
            assert isinstance(score, float)


class TestHybridRetriever:
    def test_bm25_fallback_without_dense(self, sample_docs):
        """HybridRetriever falls back to BM25 if dense encoder not loaded."""
        r = HybridRetriever()
        r._dense_available = False  # force no dense
        r.add_documents(sample_docs)
        results = r.search("Eiffel Tower Paris", k=3)
        assert len(results) >= 1
        assert results[0][0].id == "d1"

    def test_returns_tuples(self, sample_docs):
        r = HybridRetriever()
        r._dense_available = False
        r.add_documents(sample_docs)
        results = r.search("water", k=2)
        for item in results:
            assert len(item) == 2
            assert isinstance(item[0], Document)
            assert isinstance(item[1], float)

    def test_empty_index(self):
        r = HybridRetriever()
        assert r.search("test", k=3) == []
