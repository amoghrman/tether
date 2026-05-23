"""Citation enforcement: flags, strips, or abstains on unsupported claims."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Literal

from tether.types import VerificationResult

logger = logging.getLogger(__name__)

_ABSTAIN_MESSAGE = "I don't know — insufficient evidence to answer reliably."


@dataclass
class EnforcedAnswer:
    """The result of running the full Tether pipeline on a question."""

    text: str
    flagged_spans: list[tuple[int, int, str]]  # (start, end, reason)
    abstained: bool
    citations: dict[str, list[str]]  # claim_text -> list of supporting doc IDs
    verifications: list[VerificationResult] = field(default_factory=list)
    raw_answer: str = ""


class CitationEnforcer:
    """Applies citation enforcement policy to LLM answers based on verification results.

    Modes:
        "flag"    — insert [UNVERIFIED] markers after unsupported claims inline.
        "strip"   — remove sentences containing unsupported claims.
        "abstain" — if any claim is unsupported, replace the entire answer.
    """

    def __init__(
        self,
        confidence_threshold: float = 0.7,
        mode: Literal["strip", "flag", "abstain"] = "flag",
    ) -> None:
        """
        Args:
            confidence_threshold: Claims with confidence below this are treated as unsupported.
            mode: Enforcement policy.
        """
        self.confidence_threshold = confidence_threshold
        self.mode = mode

    def _is_unsupported(self, result: VerificationResult) -> bool:
        """Return True if this result should be treated as unsupported."""
        return not result.supported or result.confidence < self.confidence_threshold

    def enforce(self, answer: str, verifications: list[VerificationResult]) -> EnforcedAnswer:
        """Apply the enforcement policy to an answer given verification results.

        Args:
            answer: The raw LLM answer text.
            verifications: Verification result for each claim.

        Returns:
            EnforcedAnswer with the (possibly modified) text and metadata.
        """
        flagged_spans: list[tuple[int, int, str]] = []
        citations: dict[str, list[str]] = {}

        unsupported = [r for r in verifications if self._is_unsupported(r)]
        supported = [r for r in verifications if not self._is_unsupported(r)]

        # Build citation map for supported claims
        for result in supported:
            citations[result.claim.text] = list(result.supporting_doc_ids)

        # Record flagged spans for all unsupported claims
        for result in unsupported:
            start, end = result.claim.span
            flagged_spans.append((start, end, result.reason))

        logger.debug(
            "Enforcing: mode=%s, supported=%d, unsupported=%d",
            self.mode, len(supported), len(unsupported),
        )

        if self.mode == "abstain":
            if unsupported:
                return EnforcedAnswer(
                    text=_ABSTAIN_MESSAGE,
                    flagged_spans=flagged_spans,
                    abstained=True,
                    citations=citations,
                    verifications=verifications,
                    raw_answer=answer,
                )
            return EnforcedAnswer(
                text=answer,
                flagged_spans=[],
                abstained=False,
                citations=citations,
                verifications=verifications,
                raw_answer=answer,
            )

        if self.mode == "flag":
            modified = _insert_flags(answer, flagged_spans)
            return EnforcedAnswer(
                text=modified,
                flagged_spans=flagged_spans,
                abstained=False,
                citations=citations,
                verifications=verifications,
                raw_answer=answer,
            )

        if self.mode == "strip":
            modified = _strip_unsupported(answer, flagged_spans)
            return EnforcedAnswer(
                text=modified,
                flagged_spans=flagged_spans,
                abstained=False,
                citations=citations,
                verifications=verifications,
                raw_answer=answer,
            )

        raise ValueError(f"Unknown enforcement mode: {self.mode!r}")


def _insert_flags(text: str, spans: list[tuple[int, int, str]]) -> str:
    """Insert [UNVERIFIED] after each flagged span, processing right-to-left to preserve offsets."""
    if not spans:
        return text
    # Sort by end offset descending so insertions don't shift earlier offsets
    sorted_spans = sorted(spans, key=lambda s: s[1], reverse=True)
    result = text
    for start, end, reason in sorted_spans:
        end = min(end, len(result))
        result = result[:end] + " [UNVERIFIED]" + result[end:]
    return result


def _strip_unsupported(text: str, spans: list[tuple[int, int, str]]) -> str:
    """Remove characters within flagged spans, then clean up double spaces."""
    if not spans:
        return text
    # Build a mask of characters to keep
    keep = [True] * len(text)
    for start, end, _ in spans:
        end = min(end, len(text))
        for i in range(start, end):
            keep[i] = False
    stripped = "".join(c for c, k in zip(text, keep) if k)
    # Collapse multiple spaces/newlines
    import re
    stripped = re.sub(r"[ \t]{2,}", " ", stripped)
    stripped = re.sub(r"\n{3,}", "\n\n", stripped)
    return stripped.strip()
