"""Claim verification: determines if a claim is supported by retrieved evidence."""

from __future__ import annotations

import json
import logging
import re
from abc import ABC, abstractmethod

from tether.llm import LLMClient, MockLLM
from tether.types import Claim, Document, VerificationResult

logger = logging.getLogger(__name__)

_VERIFY_PROMPT = """\
Determine if the CLAIM is supported by the EVIDENCE below. Consider the claim supported \
only if the evidence explicitly or clearly implies it. If the evidence is absent, silent, \
or contradicts the claim, mark it as not supported.

Respond with ONLY a JSON object in this exact format (no extra text):
{{"supported": <true|false>, "confidence": <float 0.0 to 1.0>, "reason": "<short explanation>"}}

CLAIM: {claim}

EVIDENCE:
{evidence}"""

_STRIP_CODE_FENCE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)


def _parse_verification_json(raw: str) -> dict:
    """Parse JSON from verifier LLM output, stripping fences and preamble."""
    text = raw.strip()
    fence_match = _STRIP_CODE_FENCE.search(text)
    if fence_match:
        text = fence_match.group(1).strip()
    # Find first '{' and last '}'
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError(f"No JSON object found in: {raw[:200]!r}")
    return json.loads(text[start : end + 1])


class Verifier(ABC):
    """Abstract base class for claim verifiers."""

    @abstractmethod
    def verify(self, claim: Claim, evidence: list[Document]) -> VerificationResult:
        """Verify a single claim against a list of evidence documents.

        Args:
            claim: The atomic factual claim to verify.
            evidence: Retrieved documents to check against.

        Returns:
            VerificationResult with supported status, confidence, and reason.
        """


class LLMVerifier(Verifier):
    """LLM-based verifier using natural language entailment prompting."""

    def __init__(self, llm: LLMClient | MockLLM | None = None) -> None:
        """
        Args:
            llm: LLM client for verification. Defaults to LLMClient().
        """
        self._llm = llm or LLMClient()

    def verify(self, claim: Claim, evidence: list[Document]) -> VerificationResult:
        """Verify a claim against evidence documents using LLM reasoning.

        Falls back to unsupported/0.5 confidence if JSON parsing fails.
        """
        if not evidence:
            return VerificationResult(
                claim=claim,
                supported=False,
                confidence=0.0,
                supporting_doc_ids=(),
                reason="No evidence documents provided.",
            )

        evidence_text = "\n\n".join(
            f"[{doc.id}] ({doc.source})\n{doc.text}" for doc in evidence
        )
        prompt = _VERIFY_PROMPT.format(claim=claim.text, evidence=evidence_text)

        try:
            raw = self._llm.complete(prompt)
            parsed = _parse_verification_json(raw)
            supported = bool(parsed.get("supported", False))
            confidence = float(parsed.get("confidence", 0.5))
            confidence = max(0.0, min(1.0, confidence))
            reason = str(parsed.get("reason", ""))

            supporting_ids: tuple[str, ...] = ()
            if supported:
                supporting_ids = tuple(doc.id for doc in evidence)

        except (ValueError, json.JSONDecodeError, KeyError) as e:
            logger.warning("Verification JSON parse failed for claim %r: %s", claim.text[:60], e)
            supported = False
            confidence = 0.5
            reason = "Verification failed — could not parse LLM response."
            supporting_ids = ()

        return VerificationResult(
            claim=claim,
            supported=supported,
            confidence=confidence,
            supporting_doc_ids=supporting_ids,
            reason=reason,
        )


class NLIVerifier(Verifier):
    """NLI-based verifier using a cross-encoder model (placeholder for v0.2).

    Intended future implementation: cross-encoder/nli-deberta-v3-small
    from sentence-transformers to score textual entailment without an LLM call.
    """

    def __init__(self, model: str = "cross-encoder/nli-deberta-v3-small") -> None:
        self._model_name = model

    def verify(self, claim: Claim, evidence: list[Document]) -> VerificationResult:
        raise NotImplementedError(
            "NLIVerifier is not implemented in v0.1. "
            "Use LLMVerifier instead, or implement the cross-encoder integration."
        )
