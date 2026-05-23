"""Tether — open-source LLM hallucination reduction framework.

Public API surface:
    TetherPipeline: Main orchestrator. Index documents, ask questions.
    Document: A retrieved evidence document.
    EnforcedAnswer: The result of running a question through the pipeline.

Tether reduces (but does NOT eliminate) hallucinations. Hallucinations are a
structural property of large language models and cannot be reduced to zero.
"""

from tether.enforcer import EnforcedAnswer
from tether.pipeline import TetherPipeline
from tether.types import Claim, Document, VerificationResult

__version__ = "0.1.0"
__all__ = [
    "TetherPipeline",
    "Document",
    "EnforcedAnswer",
    "Claim",
    "VerificationResult",
]
