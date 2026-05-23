"""Tests for CitationEnforcer."""

import pytest

from tether.enforcer import CitationEnforcer, EnforcedAnswer, _insert_flags, _strip_unsupported
from tether.types import Claim, VerificationResult


def make_result(text: str, span: tuple, supported: bool, confidence: float = 0.9, doc_ids=("d1",)):
    claim = Claim(text=text, span=span)
    return VerificationResult(
        claim=claim,
        supported=supported,
        confidence=confidence,
        supporting_doc_ids=tuple(doc_ids) if supported else (),
        reason="test reason",
    )


class TestCitationEnforcer:
    def test_flag_mode_no_unsupported(self):
        enforcer = CitationEnforcer(mode="flag")
        answer = "Paris is the capital of France."
        verifications = [make_result("Paris is the capital of France.", (0, 31), supported=True)]
        result = enforcer.enforce(answer, verifications)
        assert result.abstained is False
        assert "[UNVERIFIED]" not in result.text
        assert "d1" in result.citations.get("Paris is the capital of France.", [])

    def test_flag_mode_with_unsupported(self):
        enforcer = CitationEnforcer(mode="flag", confidence_threshold=0.7)
        answer = "Paris is great. Napoleon was short."
        verifications = [
            make_result("Paris is great.", (0, 15), supported=True, confidence=0.9),
            make_result("Napoleon was short.", (16, 35), supported=False, confidence=0.3),
        ]
        result = enforcer.enforce(answer, verifications)
        assert "[UNVERIFIED]" in result.text
        assert result.abstained is False
        assert len(result.flagged_spans) == 1

    def test_abstain_mode_triggers(self):
        enforcer = CitationEnforcer(mode="abstain")
        answer = "Something unsupported."
        verifications = [make_result("Something unsupported.", (0, 22), supported=False)]
        result = enforcer.enforce(answer, verifications)
        assert result.abstained is True
        assert "insufficient evidence" in result.text.lower()

    def test_abstain_mode_no_trigger_when_all_supported(self):
        enforcer = CitationEnforcer(mode="abstain")
        answer = "Paris is in France."
        verifications = [make_result("Paris is in France.", (0, 19), supported=True)]
        result = enforcer.enforce(answer, verifications)
        assert result.abstained is False
        assert result.text == answer

    def test_strip_mode_removes_unsupported(self):
        enforcer = CitationEnforcer(mode="strip")
        answer = "Paris is great. Napoleon was short."
        verifications = [
            make_result("Paris is great.", (0, 15), supported=True),
            make_result("Napoleon was short.", (16, 35), supported=False),
        ]
        result = enforcer.enforce(answer, verifications)
        assert result.abstained is False
        assert "Napoleon" not in result.text

    def test_confidence_threshold_respected(self):
        # confidence=0.6 below threshold=0.7 should be treated as unsupported
        enforcer = CitationEnforcer(mode="abstain", confidence_threshold=0.7)
        answer = "Low confidence claim."
        verifications = [
            make_result("Low confidence claim.", (0, 21), supported=True, confidence=0.6)
        ]
        result = enforcer.enforce(answer, verifications)
        assert result.abstained is True

    def test_returns_enforced_answer_type(self):
        enforcer = CitationEnforcer(mode="flag")
        result = enforcer.enforce("test", [])
        assert isinstance(result, EnforcedAnswer)

    def test_raw_answer_preserved(self):
        enforcer = CitationEnforcer(mode="flag")
        answer = "Original answer."
        result = enforcer.enforce(answer, [])
        assert result.raw_answer == answer


class TestInsertFlags:
    def test_inserts_marker(self):
        text = "Paris is great. Napoleon was short."
        spans = [(16, 35, "unsupported")]
        result = _insert_flags(text, spans)
        assert "[UNVERIFIED]" in result

    def test_no_spans(self):
        text = "All good."
        assert _insert_flags(text, []) == text

    def test_multiple_spans(self):
        text = "Claim A. Claim B. Claim C."
        spans = [(0, 8, "r1"), (9, 16, "r2")]
        result = _insert_flags(text, spans)
        assert result.count("[UNVERIFIED]") == 2


class TestStripUnsupported:
    def test_strips_span(self):
        text = "Good content. Bad content."
        spans = [(14, 26, "unsupported")]
        result = _strip_unsupported(text, spans)
        assert "Bad" not in result

    def test_no_spans(self):
        text = "Nothing to strip."
        assert _strip_unsupported(text, []) == text
