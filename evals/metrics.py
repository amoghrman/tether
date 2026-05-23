"""Evaluation metrics for hallucination reduction measurement."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from evals.harness import QuestionResult

logger = logging.getLogger(__name__)


def hallucination_rate(results: list) -> float:
    """Fraction of claims marked as unsupported across all questions.

    A claim is hallucinated when the verifier marks it unsupported.
    If no claims exist across all results, returns 0.0.
    """
    total_claims = 0
    unsupported_claims = 0
    for r in results:
        for v in r.verifications:
            total_claims += 1
            if not v.supported:
                unsupported_claims += 1
    if total_claims == 0:
        return 0.0
    return unsupported_claims / total_claims


def citation_accuracy(results: list, ground_truth: list[dict]) -> float:
    """Fraction of answers whose citations include at least one gold document.

    For each question, we check if any cited doc ID appears in the gold documents.
    Questions with no citations are treated as incorrect.
    """
    if not results:
        return 0.0
    gt_by_id = {item["id"]: item for item in ground_truth}
    correct = 0
    total = 0
    for r in results:
        gt_item = gt_by_id.get(r.question_id)
        if gt_item is None:
            continue
        gold_doc_ids = {d["id"] for d in gt_item.get("documents", [])}
        cited_doc_ids: set[str] = set()
        for doc_id_list in r.enforced.citations.values():
            cited_doc_ids.update(doc_id_list)
        total += 1
        if cited_doc_ids & gold_doc_ids:
            correct += 1
    return correct / total if total > 0 else 0.0


def abstention_rate(results: list) -> float:
    """Fraction of questions where the pipeline chose to abstain."""
    if not results:
        return 0.0
    abstained = sum(1 for r in results if r.enforced.abstained)
    return abstained / len(results)


def answer_relevance(results: list, ground_truth: list[dict]) -> float:
    """Semantic similarity between Tether answers and gold answers.

    Uses sentence-transformers cosine similarity if available.
    Falls back to exact-match-word-overlap (Jaccard) otherwise.
    """
    gt_by_id = {item["id"]: item["gold_answer"] for item in ground_truth}
    pairs = []
    for r in results:
        gold = gt_by_id.get(r.question_id)
        if gold and not r.enforced.abstained:
            pairs.append((r.enforced.text, gold))

    if not pairs:
        return 0.0

    try:
        from sentence_transformers import SentenceTransformer
        import numpy as np

        model = SentenceTransformer("all-MiniLM-L6-v2")
        predicted_texts = [p[0] for p in pairs]
        gold_texts = [p[1] for p in pairs]
        pred_embs = model.encode(predicted_texts, convert_to_numpy=True, show_progress_bar=False)
        gold_embs = model.encode(gold_texts, convert_to_numpy=True, show_progress_bar=False)
        # Cosine similarity per pair
        sims = []
        for p, g in zip(pred_embs, gold_embs):
            cos_sim = float(np.dot(p, g) / (np.linalg.norm(p) * np.linalg.norm(g) + 1e-10))
            sims.append(cos_sim)
        return float(np.mean(sims))
    except ImportError:
        logger.warning("sentence-transformers not available. Falling back to Jaccard similarity.")
        scores = []
        for pred, gold in pairs:
            pred_words = set(pred.lower().split())
            gold_words = set(gold.lower().split())
            union = pred_words | gold_words
            if not union:
                scores.append(0.0)
            else:
                scores.append(len(pred_words & gold_words) / len(union))
        return sum(scores) / len(scores) if scores else 0.0


def baseline_hallucination_rate(results: list) -> float:
    """Hallucination rate for baseline (unverified) answers.

    Estimates hallucination by checking how many claims in the raw answer
    are unsupported — using the same verifier logic stored in each result.
    """
    total = 0
    unsupported = 0
    for r in results:
        for v in r.baseline_verifications:
            total += 1
            if not v.supported:
                unsupported += 1
    if total == 0:
        return 0.0
    return unsupported / total
