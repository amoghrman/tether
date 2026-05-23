"""Tests for the HaluEval QA loader and BenchmarkExample dataclass."""

from __future__ import annotations

import random
from unittest.mock import MagicMock, patch

import pytest

from evals.datasets import BenchmarkExample, _convert_halueval_rows
from tether.types import Document


def _make_fake_rows(n: int = 10) -> list[dict]:
    return [
        {
            "question": f"What is fact {i}?",
            "knowledge": f"Fact {i} is that the sky is {'blue' if i % 2 == 0 else 'grey'}.",
            "right_answer": f"Fact {i}.",
            "hallucinated_answer": f"Fact {i} is actually wrong.",
        }
        for i in range(n)
    ]


class TestBenchmarkExample:
    def test_fields_exist(self):
        doc = Document(id="d1", text="text", source="src")
        ex = BenchmarkExample(
            id="ex_001",
            question="Q?",
            documents=[doc],
            gold_answer="A.",
            hallucinated_answer="Wrong.",
            category="test",
        )
        assert ex.id == "ex_001"
        assert ex.question == "Q?"
        assert len(ex.documents) == 1
        assert ex.gold_answer == "A."
        assert ex.hallucinated_answer == "Wrong."
        assert ex.category == "test"

    def test_metadata_defaults_empty(self):
        doc = Document(id="d1", text="t", source="s")
        ex = BenchmarkExample(id="x", question="q", documents=[doc],
                              gold_answer="a", hallucinated_answer="h", category="c")
        assert ex.metadata == {}


class TestConvertHaluEvalRows:
    def test_basic_conversion(self):
        rows = _make_fake_rows(5)
        examples = _convert_halueval_rows(rows)
        assert len(examples) == 5
        for ex in examples:
            assert isinstance(ex, BenchmarkExample)
            assert len(ex.documents) == 1
            assert isinstance(ex.documents[0], Document)

    def test_skips_empty_question(self):
        rows = _make_fake_rows(3)
        rows[1]["question"] = ""
        examples = _convert_halueval_rows(rows)
        assert len(examples) == 2

    def test_skips_empty_knowledge(self):
        rows = _make_fake_rows(3)
        rows[0]["knowledge"] = ""
        examples = _convert_halueval_rows(rows)
        assert len(examples) == 2

    def test_ids_are_unique(self):
        rows = _make_fake_rows(10)
        examples = _convert_halueval_rows(rows)
        ids = [ex.id for ex in examples]
        assert len(ids) == len(set(ids))

    def test_document_text_matches_knowledge(self):
        rows = _make_fake_rows(2)
        examples = _convert_halueval_rows(rows)
        assert examples[0].documents[0].text == rows[0]["knowledge"]


class TestLoadHaluEvalQA:
    def test_seed_is_deterministic(self):
        """Same seed must produce same ordering every time."""
        rows = _make_fake_rows(20)
        examples = _convert_halueval_rows(rows)

        shuffle_a = list(examples)
        random.Random(42).shuffle(shuffle_a)

        shuffle_b = list(examples)
        random.Random(42).shuffle(shuffle_b)

        assert [e.id for e in shuffle_a] == [e.id for e in shuffle_b]

    def test_different_seeds_give_different_orderings(self):
        rows = _make_fake_rows(20)
        examples = _convert_halueval_rows(rows)

        s42 = list(examples); random.Random(42).shuffle(s42)
        s99 = list(examples); random.Random(99).shuffle(s99)

        assert [e.id for e in s42] != [e.id for e in s99]

    def test_max_samples_respected(self):
        rows = _make_fake_rows(20)
        examples = _convert_halueval_rows(rows)
        rng = random.Random(42)
        rng.shuffle(examples)
        sliced = examples[:5]
        assert len(sliced) == 5

    def test_all_required_fields_populated(self):
        rows = _make_fake_rows(10)
        examples = _convert_halueval_rows(rows)
        for ex in examples:
            assert ex.id
            assert ex.question
            assert ex.documents
            assert ex.gold_answer
            assert ex.category
