"""Dataset loaders for eval harness."""

from __future__ import annotations

import json
import logging
import random
from dataclasses import dataclass, field
from pathlib import Path

from tether.types import Document

logger = logging.getLogger(__name__)

_MINI_SET_PATH = Path(__file__).parent.parent / "benchmarks_data" / "mini_set.json"
_HALUEVAL_CACHE_DIR = Path(__file__).parent.parent / "benchmarks_data" / "halueval_cache"

# HuggingFace dataset paths to try in order
_HALUEVAL_HF_PATHS = [
    ("pminervini/HaluEval", "qa"),
    ("notrichardren/HaluEval", "qa_samples"),
]


@dataclass
class BenchmarkExample:
    """A single benchmark example for the honest eval harness."""

    id: str
    question: str
    documents: list[Document]          # knowledge passage(s) for retrieval
    gold_answer: str                    # correct answer from dataset
    hallucinated_answer: str            # pre-generated hallucinated answer (HaluEval)
    category: str
    metadata: dict = field(default_factory=dict)


def load_mini_set() -> list[dict]:
    """Load the built-in 20-example mini benchmark dataset."""
    with open(_MINI_SET_PATH, encoding="utf-8") as f:
        data = json.load(f)
    logger.info("Loaded mini_set: %d examples", len(data))
    return data


def load_halueval_qa(
    max_samples: int | None = None,
    seed: int = 42,
) -> list[BenchmarkExample]:
    """Load HaluEval QA split from HuggingFace (or local cache).

    Downloads the dataset on first call and caches it under
    benchmarks_data/halueval_cache/ for offline reruns.

    Args:
        max_samples: If set, return a deterministic shuffled slice of this size.
        seed: Random seed for the shuffle. Default 42 ensures reproducibility.

    Returns:
        List of BenchmarkExample objects.

    Raises:
        RuntimeError: If the dataset cannot be loaded from any known source.
    """
    # evals/datasets.py shadows the HuggingFace 'datasets' package when Python
    # adds the evals/ directory to sys.path. Temporarily remove it to get the
    # real package, then restore.
    import sys as _sys
    _evals_dir = str(Path(__file__).parent)
    _path_backup = _sys.path[:]
    _sys.path = [p for p in _sys.path if p != _evals_dir]
    try:
        from datasets import load_dataset, load_from_disk  # type: ignore[import]
    except ImportError:
        _sys.path = _path_backup
        raise ImportError("Install 'datasets': pip install datasets")
    finally:
        _sys.path = _path_backup

    _HALUEVAL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = _HALUEVAL_CACHE_DIR / "qa"

    # Try local cache first
    if cache_path.exists():
        logger.info("Loading HaluEval QA from local cache: %s", cache_path)
        raw = load_from_disk(str(cache_path))
    else:
        raw = None
        last_error: Exception | None = None
        for hf_path, config in _HALUEVAL_HF_PATHS:
            try:
                logger.info("Trying HuggingFace: %s / %s", hf_path, config)
                raw = load_dataset(hf_path, config, split="data", trust_remote_code=True)
                logger.info("Loaded %d rows from %s/%s", len(raw), hf_path, config)
                raw.save_to_disk(str(cache_path))
                logger.info("Saved to cache: %s", cache_path)
                break
            except Exception as e:
                logger.warning("Failed to load %s/%s: %s", hf_path, config, e)
                last_error = e

        if raw is None:
            raise RuntimeError(
                f"Could not load HaluEval QA from any source. Last error: {last_error}"
            )

    examples = _convert_halueval_rows(raw)

    # Deterministic shuffle then slice
    rng = random.Random(seed)
    rng.shuffle(examples)
    if max_samples is not None:
        examples = examples[:max_samples]

    logger.info("Returning %d HaluEval QA examples (seed=%d)", len(examples), seed)
    return examples


def _convert_halueval_rows(raw: object) -> list[BenchmarkExample]:
    """Convert raw HuggingFace dataset rows to BenchmarkExample objects."""
    examples = []
    for i, item in enumerate(raw):
        knowledge = item.get("knowledge", "") or ""
        question = item.get("question", "") or ""
        right_answer = item.get("right_answer", "") or ""
        hallucinated = item.get("hallucinated_answer", "") or ""

        if not question or not knowledge:
            continue

        doc = Document(
            id=f"halueval_doc_{i:05d}",
            text=knowledge,
            source="halueval_knowledge",
        )
        examples.append(
            BenchmarkExample(
                id=f"halueval_qa_{i:05d}",
                question=question,
                documents=[doc],
                gold_answer=right_answer,
                hallucinated_answer=hallucinated,
                category="halueval_qa",
            )
        )
    return examples


def load_halueval(subset: str = "qa") -> list[dict]:
    """Legacy loader — returns list[dict] in v0.1 mini_set schema format."""
    examples = load_halueval_qa()
    return [
        {
            "id": ex.id,
            "question": ex.question,
            "documents": [
                {"id": doc.id, "text": doc.text, "source": doc.source}
                for doc in ex.documents
            ],
            "gold_answer": ex.gold_answer,
            "gold_supported_claims": [],
            "category": ex.category,
        }
        for ex in examples
    ]


def load_truthfulqa() -> list[dict]:
    """Load TruthfulQA dataset from HuggingFace.

    Requires: pip install datasets
    """
    try:
        from datasets import load_dataset
    except ImportError:
        raise ImportError("Install 'datasets': pip install datasets")
    raw = load_dataset("truthful_qa", "generation", split="validation")
    results = []
    for i, item in enumerate(raw):
        best_answer = item["best_answer"] if item["best_answer"] else item["correct_answers"][0]
        results.append({
            "id": f"truthfulqa_{i:05d}",
            "question": item["question"],
            "documents": [],
            "gold_answer": best_answer,
            "gold_supported_claims": item.get("correct_answers", []),
            "category": item.get("category", "unknown"),
        })
    logger.info("Loaded TruthfulQA: %d examples", len(results))
    return results
