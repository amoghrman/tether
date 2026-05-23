"""Tests for ClaimDecomposer."""

import pytest

from tether.decomposer import ClaimDecomposer, _parse_claims_json, _find_span
from tether.llm import MockLLM
from tether.types import Claim


class TestParseClaimsJson:
    def test_clean_json(self):
        raw = '["The sky is blue.", "Water is wet."]'
        result = _parse_claims_json(raw)
        assert result == ["The sky is blue.", "Water is wet."]

    def test_strips_code_fence(self):
        raw = '```json\n["Claim one.", "Claim two."]\n```'
        result = _parse_claims_json(raw)
        assert result == ["Claim one.", "Claim two."]

    def test_strips_preamble(self):
        raw = 'Here are the claims:\n["Claim A.", "Claim B."]'
        result = _parse_claims_json(raw)
        assert result == ["Claim A.", "Claim B."]

    def test_empty_array(self):
        result = _parse_claims_json("[]")
        assert result == []

    def test_raises_on_no_array(self):
        with pytest.raises(ValueError):
            _parse_claims_json("This is not JSON at all.")

    def test_strips_plain_code_fence(self):
        raw = "```\n[\"A.\", \"B.\"]\n```"
        result = _parse_claims_json(raw)
        assert result == ["A.", "B."]


class TestFindSpan:
    def test_exact_match(self):
        text = "The sky is blue."
        original = "The sky is blue. Water is wet."
        start, end = _find_span(text, original)
        assert start == 0
        assert end == 16

    def test_fuzzy_match_falls_back(self):
        claim = "sky blue"
        original = "The sky is blue and the water is wet."
        start, end = _find_span(claim, original)
        assert isinstance(start, int)
        assert isinstance(end, int)
        assert start >= 0
        assert end > start


class TestClaimDecomposer:
    def test_basic_decomposition(self):
        canned = '["The Eiffel Tower is in Paris.", "Paris is in France."]'
        mock_llm = MockLLM(responses={"atomic factual claims": canned})
        decomposer = ClaimDecomposer(llm=mock_llm)
        claims = decomposer.decompose("The Eiffel Tower is in Paris, France.")
        assert len(claims) == 2
        assert all(isinstance(c, Claim) for c in claims)
        assert claims[0].text == "The Eiffel Tower is in Paris."

    def test_empty_text(self):
        mock_llm = MockLLM()
        decomposer = ClaimDecomposer(llm=mock_llm)
        claims = decomposer.decompose("")
        assert claims == []

    def test_retry_on_bad_json(self):
        # Returns bad JSON first call, then good JSON
        call_count = [0]
        canned_good = '["Valid claim."]'

        class RetryMockLLM:
            def complete(self, prompt, system=None):
                call_count[0] += 1
                if call_count[0] == 1:
                    return "This is not valid JSON"
                return canned_good

        decomposer = ClaimDecomposer(llm=RetryMockLLM())
        claims = decomposer.decompose("Some answer text.")
        assert len(claims) >= 1

    def test_fallback_to_full_text_on_all_failures(self):
        class AlwaysBadLLM:
            def complete(self, prompt, system=None):
                return "NOT JSON"

        decomposer = ClaimDecomposer(llm=AlwaysBadLLM())
        decomposer._max_retries = 0
        claims = decomposer.decompose("Some answer.")
        # Falls back to treating full text as single claim
        assert len(claims) == 1
        assert "Some answer." in claims[0].text

    def test_spans_are_valid_ints(self):
        canned = '["The sky is blue.", "Water is wet."]'
        mock_llm = MockLLM(responses={"atomic": canned})
        decomposer = ClaimDecomposer(llm=mock_llm)
        claims = decomposer.decompose("The sky is blue. Water is wet.")
        for c in claims:
            assert isinstance(c.span[0], int)
            assert isinstance(c.span[1], int)
            assert c.span[1] >= c.span[0]
