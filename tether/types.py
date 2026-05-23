"""Core data types for the Tether framework."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Document:
    """A retrieved document used as evidence for claim verification."""

    id: str
    text: str
    source: str  # URL, filename, or arbitrary identifier
    metadata: dict = field(default_factory=dict)

    def __hash__(self) -> int:
        return hash((self.id, self.text, self.source))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Document):
            return NotImplemented
        return self.id == other.id and self.text == other.text and self.source == other.source


@dataclass(frozen=True)
class Claim:
    """An atomic factual claim extracted from an LLM answer."""

    text: str
    span: tuple[int, int]  # char offsets in the original answer

    def __hash__(self) -> int:
        return hash((self.text, self.span))


@dataclass(frozen=True)
class VerificationResult:
    """Result of verifying a single claim against retrieved evidence."""

    claim: Claim
    supported: bool
    confidence: float  # 0.0 to 1.0
    supporting_doc_ids: tuple[str, ...]  # frozen for hashability
    reason: str  # short explanation from verifier

    def __hash__(self) -> int:
        return hash((self.claim, self.supported, self.confidence, self.supporting_doc_ids, self.reason))
