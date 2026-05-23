"""Tests for LLMVerifier."""

import pytest

from tether.llm import MockLLM
from tether.types import Claim, Document, VerificationResult
from tether.verifier import LLMVerifier, NLIVerifier


@pytest.fixture
def sample_claim():
    return Claim(text="The Eiffel Tower is in Paris.", span=(0, 30))


@pytest.fixture
def supporting_doc():
    return Document(
        id="d1",
        text="The Eiffel Tower is a famous landmark located in Paris, France.",
        source="wiki",
    )


@pytest.fixture
def contradicting_doc():
    return Document(
        id="d2",
        text="The Eiffel Tower is located in London, England.",
        source="wrong_wiki",
    )


class TestLLMVerifier:
    def test_supported_claim(self, sample_claim, supporting_doc):
        mock_response = '{"supported": true, "confidence": 0.95, "reason": "Evidence confirms Paris."}'
        mock_llm = MockLLM(responses={"determine if": mock_response})
        verifier = LLMVerifier(llm=mock_llm)
        result = verifier.verify(sample_claim, [supporting_doc])
        assert isinstance(result, VerificationResult)
        assert result.supported is True
        assert result.confidence == pytest.approx(0.95)
        assert "d1" in result.supporting_doc_ids

    def test_unsupported_claim(self, sample_claim, contradicting_doc):
        mock_response = '{"supported": false, "confidence": 0.9, "reason": "Evidence says London, not Paris."}'
        mock_llm = MockLLM(responses={"determine if": mock_response})
        verifier = LLMVerifier(llm=mock_llm)
        result = verifier.verify(sample_claim, [contradicting_doc])
        assert result.supported is False
        assert result.confidence == pytest.approx(0.9)
        assert len(result.supporting_doc_ids) == 0

    def test_no_evidence(self, sample_claim):
        verifier = LLMVerifier(llm=MockLLM())
        result = verifier.verify(sample_claim, [])
        assert result.supported is False
        assert result.confidence == 0.0

    def test_bad_json_fallback(self, sample_claim, supporting_doc):
        mock_llm = MockLLM(responses={"determine if": "This is not JSON."})
        verifier = LLMVerifier(llm=mock_llm)
        result = verifier.verify(sample_claim, [supporting_doc])
        # Should fall back gracefully
        assert isinstance(result, VerificationResult)
        assert result.supported is False
        assert result.confidence == pytest.approx(0.5)

    def test_confidence_clamped_to_range(self, sample_claim, supporting_doc):
        mock_response = '{"supported": true, "confidence": 1.5, "reason": "Overclaiming."}'
        mock_llm = MockLLM(responses={"determine if": mock_response})
        verifier = LLMVerifier(llm=mock_llm)
        result = verifier.verify(sample_claim, [supporting_doc])
        assert 0.0 <= result.confidence <= 1.0

    def test_result_has_claim_reference(self, sample_claim, supporting_doc):
        mock_response = '{"supported": true, "confidence": 0.8, "reason": "OK."}'
        mock_llm = MockLLM(responses={"determine if": mock_response})
        verifier = LLMVerifier(llm=mock_llm)
        result = verifier.verify(sample_claim, [supporting_doc])
        assert result.claim == sample_claim


class TestNLIVerifier:
    def test_raises_not_implemented(self, sample_claim, supporting_doc):
        verifier = NLIVerifier()
        with pytest.raises(NotImplementedError):
            verifier.verify(sample_claim, [supporting_doc])
