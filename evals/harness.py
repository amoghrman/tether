"""Eval harness: runs a TetherPipeline on a dataset and produces a report."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from tether.decomposer import ClaimDecomposer
from tether.enforcer import CitationEnforcer, EnforcedAnswer
from tether.llm import LLMClient
from tether.pipeline import TetherPipeline
from tether.retriever import BM25Retriever
from tether.types import Document, VerificationResult
from tether.verifier import LLMVerifier

logger = logging.getLogger(__name__)


@dataclass
class QuestionResult:
    """Stores results for a single question in the eval run."""

    question_id: str
    question: str
    raw_answer: str
    enforced: EnforcedAnswer
    verifications: list[VerificationResult]
    baseline_verifications: list[VerificationResult]
    latency_seconds: float
    ground_truth: dict


@dataclass
class EvalReport:
    """Aggregate report from an eval run."""

    run_timestamp: str
    dataset_name: str
    total_questions: int
    tether_hallucination_rate: float
    baseline_hallucination_rate: float
    abstention_rate: float
    citation_accuracy: float
    answer_relevance: float
    avg_latency_seconds: float
    per_question: list[QuestionResult] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Serialize to a plain dict (JSON-serializable)."""
        return {
            "run_timestamp": self.run_timestamp,
            "dataset_name": self.dataset_name,
            "total_questions": self.total_questions,
            "tether_hallucination_rate": self.tether_hallucination_rate,
            "baseline_hallucination_rate": self.baseline_hallucination_rate,
            "abstention_rate": self.abstention_rate,
            "citation_accuracy": self.citation_accuracy,
            "answer_relevance": self.answer_relevance,
            "avg_latency_seconds": self.avg_latency_seconds,
            "metadata": self.metadata,
            "per_question": [
                {
                    "id": r.question_id,
                    "question": r.question,
                    "raw_answer": r.raw_answer,
                    "enforced_answer": r.enforced.text,
                    "abstained": r.enforced.abstained,
                    "num_claims": len(r.verifications),
                    "supported_claims": sum(1 for v in r.verifications if v.supported),
                    "unsupported_claims": sum(1 for v in r.verifications if not v.supported),
                    "baseline_unsupported": sum(1 for v in r.baseline_verifications if not v.supported),
                    "latency_seconds": r.latency_seconds,
                }
                for r in self.per_question
            ],
        }

    def to_markdown(self) -> str:
        """Render the report as a Markdown string."""
        lines = [
            "# Tether Eval Report",
            "",
            f"**Run timestamp:** {self.run_timestamp}  ",
            f"**Dataset:** {self.dataset_name}  ",
            f"**Total questions:** {self.total_questions}",
            "",
            "## Summary Metrics",
            "",
            "| Metric | Baseline (raw LLM) | Tether |",
            "|--------|-------------------|--------|",
            f"| Hallucination rate | {self.baseline_hallucination_rate:.1%} | {self.tether_hallucination_rate:.1%} |",
            f"| Abstention rate | N/A | {self.abstention_rate:.1%} |",
            f"| Citation accuracy | N/A | {self.citation_accuracy:.1%} |",
            f"| Answer relevance (semantic) | N/A | {self.answer_relevance:.3f} |",
            f"| Avg latency (seconds) | N/A | {self.avg_latency_seconds:.2f}s |",
            "",
            "## Interpretation",
            "",
        ]

        delta = self.baseline_hallucination_rate - self.tether_hallucination_rate
        if delta > 0:
            lines.append(
                f"Tether reduced the hallucination rate by **{delta:.1%} absolute** "
                f"({self.baseline_hallucination_rate:.1%} → {self.tether_hallucination_rate:.1%})."
            )
        elif delta < 0:
            lines.append(
                f"⚠️ Tether *increased* the apparent hallucination rate by {-delta:.1%} absolute. "
                "This may indicate the verifier is being more conservative than the baseline measurement."
            )
        else:
            lines.append("Tether showed no change in hallucination rate on this dataset.")

        lines += [
            "",
            "> **Disclaimer:** Tether reduces but does NOT eliminate hallucinations. "
            "Hallucinations are a structural property of large language models. "
            "These metrics reflect performance on a 20-example mini benchmark and should not be "
            "generalized without further evaluation on production data.",
            "",
            "## Per-Question Results",
            "",
            "| ID | Category | Claims | Supported | Unsupported | Abstained | Latency |",
            "|----|----------|--------|-----------|-------------|-----------|---------|",
        ]

        for r in self.per_question:
            n_claims = len(r.verifications)
            n_supported = sum(1 for v in r.verifications if v.supported)
            n_unsupported = n_claims - n_supported
            cat = r.ground_truth.get("category", "?")
            lines.append(
                f"| {r.question_id} | {cat} | {n_claims} | {n_supported} | {n_unsupported} | "
                f"{'Yes' if r.enforced.abstained else 'No'} | {r.latency_seconds:.1f}s |"
            )

        return "\n".join(lines)


class EvalHarness:
    """Runs a TetherPipeline against a dataset and measures hallucination metrics.

    For each question:
    1. Indexes the provided documents.
    2. Runs the full Tether pipeline (retrieve → generate → decompose → verify → enforce).
    3. Also runs baseline: same generation but verifies the raw answer with the same verifier,
       so the comparison is apples-to-apples.
    """

    def __init__(self, pipeline: TetherPipeline | None = None) -> None:
        self._pipeline = pipeline

    def run(self, dataset: list[dict], max_samples: int | None = None) -> EvalReport:
        """Run the eval on a dataset.

        Args:
            dataset: List of dicts following mini_set.json schema.
            max_samples: If set, only evaluate the first N samples.

        Returns:
            EvalReport with per-question results and aggregate metrics.
        """
        from evals.metrics import (
            abstention_rate,
            answer_relevance,
            baseline_hallucination_rate,
            citation_accuracy,
            hallucination_rate,
        )

        samples = dataset[:max_samples] if max_samples else dataset
        logger.info("Starting eval on %d samples", len(samples))
        results: list[QuestionResult] = []

        for item in samples:
            q_result = self._run_single(item)
            results.append(q_result)
            logger.info(
                "[%s] claims=%d supported=%d abstained=%s latency=%.1fs",
                item["id"],
                len(q_result.verifications),
                sum(1 for v in q_result.verifications if v.supported),
                q_result.enforced.abstained,
                q_result.latency_seconds,
            )

        report = EvalReport(
            run_timestamp=datetime.now(timezone.utc).isoformat(),
            dataset_name="mini_set",
            total_questions=len(results),
            tether_hallucination_rate=hallucination_rate(results),
            baseline_hallucination_rate=baseline_hallucination_rate(results),
            abstention_rate=abstention_rate(results),
            citation_accuracy=citation_accuracy(results, dataset),
            answer_relevance=answer_relevance(results, dataset),
            avg_latency_seconds=sum(r.latency_seconds for r in results) / len(results) if results else 0.0,
            per_question=results,
        )
        return report

    def _run_single(self, item: dict) -> QuestionResult:
        """Run the pipeline on a single dataset item and return a QuestionResult."""
        # Build a fresh pipeline with the item's documents
        llm = self._pipeline._llm if self._pipeline else LLMClient()
        retriever = BM25Retriever()
        decomposer = ClaimDecomposer(llm=llm)
        verifier = LLMVerifier(llm=llm)
        enforcer = CitationEnforcer(mode="flag", confidence_threshold=0.7)

        docs = [
            Document(id=d["id"], text=d["text"], source=d["source"])
            for d in item.get("documents", [])
        ]
        retriever.add_documents(docs)

        pipeline = TetherPipeline(
            llm=llm,
            retriever=retriever,
            decomposer=decomposer,
            verifier=verifier,
            enforcer=enforcer,
        )

        start = time.monotonic()
        enforced = pipeline.ask(item["question"])
        elapsed = time.monotonic() - start

        # Baseline: ask the LLM WITHOUT any context (parametric knowledge only),
        # then verify those claims against the same documents.
        # This measures how often the LLM's intrinsic knowledge diverges from
        # what the knowledge-base documents say — the true hallucination gap.
        # If baseline generation fails (e.g. daily token quota), skip gracefully.
        try:
            baseline_raw = pipeline.generate_no_context(item["question"])
            baseline_claims = decomposer.decompose(baseline_raw)
            baseline_verifications = [verifier.verify(c, docs) for c in baseline_claims]
        except Exception as e:
            logger.warning("Baseline generation failed for %s: %s. Skipping baseline.", item["id"], e)
            baseline_verifications = []

        return QuestionResult(
            question_id=item["id"],
            question=item["question"],
            raw_answer=enforced.raw_answer,
            enforced=enforced,
            verifications=enforced.verifications,
            baseline_verifications=baseline_verifications,
            latency_seconds=elapsed,
            ground_truth=item,
        )
