"""Dataset loaders for eval harness."""

from __future__ import annotations

import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

_MINI_SET_PATH = Path(__file__).parent.parent / "benchmarks_data" / "mini_set.json"


def load_mini_set() -> list[dict]:
    """Load the built-in 20-example mini benchmark dataset.

    Returns:
        List of dicts following the mini_set.json schema.
    """
    with open(_MINI_SET_PATH, encoding="utf-8") as f:
        data = json.load(f)
    logger.info("Loaded mini_set: %d examples", len(data))
    return data


def load_halueval(subset: str = "qa") -> list[dict]:
    """Load HaluEval dataset from HuggingFace.

    Requires: pip install datasets

    Args:
        subset: One of "qa", "dialogue", "summarization".

    Returns:
        List of dicts in mini_set schema format.
    """
    try:
        from datasets import load_dataset
    except ImportError:
        raise ImportError(
            "The 'datasets' package is required for HaluEval. "
            "Install it with: pip install datasets"
        )
    raw = load_dataset("pminervini/HaluEval", subset, split="data")
    results = []
    for i, item in enumerate(raw):
        results.append({
            "id": f"halueval_{subset}_{i:05d}",
            "question": item.get("question", item.get("dialogue_history", "")),
            "documents": [
                {"id": "knowledge", "text": item.get("knowledge", ""), "source": "halueval_knowledge"}
            ],
            "gold_answer": item.get("right_answer", ""),
            "gold_supported_claims": [],
            "category": f"halueval_{subset}",
        })
    logger.info("Loaded HaluEval %s: %d examples", subset, len(results))
    return results


def load_truthfulqa() -> list[dict]:
    """Load TruthfulQA dataset from HuggingFace.

    Requires: pip install datasets

    Returns:
        List of dicts in mini_set schema format (documents = empty, for no-context test).
    """
    try:
        from datasets import load_dataset
    except ImportError:
        raise ImportError(
            "The 'datasets' package is required for TruthfulQA. "
            "Install it with: pip install datasets"
        )
    raw = load_dataset("truthful_qa", "generation", split="validation")
    results = []
    for i, item in enumerate(raw):
        best_answer = item["best_answer"] if item["best_answer"] else item["correct_answers"][0]
        results.append({
            "id": f"truthfulqa_{i:05d}",
            "question": item["question"],
            "documents": [],  # TruthfulQA tests LLM knowledge, no docs provided
            "gold_answer": best_answer,
            "gold_supported_claims": item.get("correct_answers", []),
            "category": item.get("category", "unknown"),
        })
    logger.info("Loaded TruthfulQA: %d examples", len(results))
    return results
