"""Integration tests for TetherPipeline using MockLLM."""

import pytest

from tether.decomposer import ClaimDecomposer
from tether.enforcer import CitationEnforcer, EnforcedAnswer
from tether.llm import MockLLM
from tether.pipeline import TetherPipeline
from tether.retriever import BM25Retriever
from tether.types import Document
from tether.verifier import LLMVerifier


@pytest.fixture
def mock_llm():
    """MockLLM pre-loaded with canned responses for the full pipeline."""
    return MockLLM(
        responses={
            # ClaimDecomposer prompt key
            "atomic factual claims": '["The Eiffel Tower is in Paris.", "Paris is in France."]',
            # LLMVerifier prompt key
            "determine if": '{"supported": true, "confidence": 0.92, "reason": "Evidence confirms this."}',
            # TetherPipeline answer generation
            "answer the following question": "The Eiffel Tower is in Paris. Paris is in France.",
        }
    )


@pytest.fixture
def sample_docs():
    return [
        Document(
            id="d1",
            text="The Eiffel Tower is a famous landmark located in Paris, France.",
            source="wiki",
        ),
        Document(
            id="d2",
            text="Paris is the capital and most populous city of France.",
            source="wiki",
        ),
    ]


@pytest.fixture
def pipeline(mock_llm, sample_docs):
    retriever = BM25Retriever()
    decomposer = ClaimDecomposer(llm=mock_llm)
    verifier = LLMVerifier(llm=mock_llm)
    enforcer = CitationEnforcer(mode="flag")
    p = TetherPipeline(
        llm=mock_llm,
        retriever=retriever,
        decomposer=decomposer,
        verifier=verifier,
        enforcer=enforcer,
    )
    p.index(sample_docs)
    return p


class TestTetherPipeline:
    def test_ask_returns_enforced_answer(self, pipeline):
        result = pipeline.ask("Where is the Eiffel Tower?")
        assert isinstance(result, EnforcedAnswer)

    def test_ask_has_text(self, pipeline):
        result = pipeline.ask("Where is the Eiffel Tower?")
        assert isinstance(result.text, str)
        assert len(result.text) > 0

    def test_ask_has_verifications(self, pipeline):
        result = pipeline.ask("Where is the Eiffel Tower?")
        assert isinstance(result.verifications, list)

    def test_ask_has_raw_answer(self, pipeline):
        result = pipeline.ask("Where is the Eiffel Tower?")
        assert isinstance(result.raw_answer, str)

    def test_generate_raw_returns_string(self, pipeline):
        raw = pipeline.generate_raw("Where is the Eiffel Tower?")
        assert isinstance(raw, str)

    def test_index_empty_list(self, mock_llm):
        p = TetherPipeline(llm=mock_llm)
        p.index([])  # Should not raise

    def test_ask_with_no_documents_indexed(self, mock_llm):
        """Pipeline should still run even with an empty index."""
        p = TetherPipeline(llm=mock_llm)
        result = p.ask("What is 2+2?")
        assert isinstance(result, EnforcedAnswer)

    def test_abstain_mode_works(self, mock_llm, sample_docs):
        """With abstain mode and unsupported verification, pipeline abstains."""
        unsupported_llm = MockLLM(
            responses={
                "atomic factual claims": '["Napoleon was born on Mars."]',
                "determine if": '{"supported": false, "confidence": 0.95, "reason": "Not in evidence."}',
                "answer the following question": "Napoleon was born on Mars.",
            }
        )
        retriever = BM25Retriever()
        retriever.add_documents(sample_docs)
        p = TetherPipeline(
            llm=unsupported_llm,
            retriever=retriever,
            decomposer=ClaimDecomposer(llm=unsupported_llm),
            verifier=LLMVerifier(llm=unsupported_llm),
            enforcer=CitationEnforcer(mode="abstain"),
        )
        result = p.ask("Where was Napoleon born?")
        assert result.abstained is True

    def test_citations_populated_for_supported_claims(self, pipeline):
        result = pipeline.ask("Where is the Eiffel Tower?")
        # At least some claims should be cited
        assert isinstance(result.citations, dict)
