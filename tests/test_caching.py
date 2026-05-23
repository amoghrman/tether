"""Tests for the SQLite LLM call cache."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from evals.cache import CachedLLM, LLMCache
from tether.llm import MockLLM


@pytest.fixture
def tmp_db(tmp_path):
    return str(tmp_path / "test_cache.sqlite")


class TestLLMCache:
    def test_miss_then_hit(self, tmp_db):
        cache = LLMCache(tmp_db)
        assert cache.get("model-x", "hello prompt") is None
        cache.put("model-x", "hello prompt", "hello response")
        assert cache.get("model-x", "hello prompt") == "hello response"

    def test_different_model_is_miss(self, tmp_db):
        cache = LLMCache(tmp_db)
        cache.put("model-a", "prompt", "response-a")
        assert cache.get("model-b", "prompt") is None

    def test_different_prompt_is_miss(self, tmp_db):
        cache = LLMCache(tmp_db)
        cache.put("model-x", "prompt-1", "response-1")
        assert cache.get("model-x", "prompt-2") is None

    def test_duplicate_put_is_idempotent(self, tmp_db):
        cache = LLMCache(tmp_db)
        cache.put("m", "p", "r1")
        cache.put("m", "p", "r2")  # should not overwrite (INSERT OR IGNORE)
        assert cache.get("m", "p") == "r1"

    def test_size_increments(self, tmp_db):
        cache = LLMCache(tmp_db)
        assert cache.size() == 0
        cache.put("m", "p1", "r1")
        assert cache.size() == 1
        cache.put("m", "p2", "r2")
        assert cache.size() == 2

    def test_persists_across_instances(self, tmp_db):
        cache1 = LLMCache(tmp_db)
        cache1.put("model", "persistent prompt", "persistent response")
        cache1.close()

        cache2 = LLMCache(tmp_db)
        assert cache2.get("model", "persistent prompt") == "persistent response"
        cache2.close()

    def test_context_manager(self, tmp_path):
        db = str(tmp_path / "ctx.sqlite")
        with LLMCache(db) as c:
            c.put("m", "p", "r")
            assert c.get("m", "p") == "r"


class TestCachedLLM:
    def test_cache_miss_calls_underlying_llm(self, tmp_db):
        mock = MockLLM(responses={"test": "mocked response"})
        cache = LLMCache(tmp_db)
        clm = CachedLLM(mock, cache, model="test-model")

        result = clm.complete("test prompt")
        assert result == "mocked response"
        assert clm.cache_misses == 1
        assert clm.cache_hits == 0

    def test_cache_hit_skips_llm(self, tmp_db):
        call_count = [0]

        class CountingLLM:
            def complete(self, prompt, system=None):
                call_count[0] += 1
                return "live response"

        cache = LLMCache(tmp_db)
        clm = CachedLLM(CountingLLM(), cache, model="m")

        # First call: miss, goes to LLM
        r1 = clm.complete("same prompt")
        assert call_count[0] == 1
        assert clm.cache_hits == 0
        assert clm.cache_misses == 1

        # Second call: hit, does NOT call LLM again
        r2 = clm.complete("same prompt")
        assert call_count[0] == 1  # still 1 — LLM was NOT called
        assert clm.cache_hits == 1
        assert r1 == r2

    def test_different_prompts_each_call_through(self, tmp_db):
        mock = MockLLM()
        cache = LLMCache(tmp_db)
        clm = CachedLLM(mock, cache, model="m")

        clm.complete("prompt A")
        clm.complete("prompt B")
        assert clm.cache_misses == 2
        assert cache.size() == 2

    def test_model_property(self, tmp_db):
        clm = CachedLLM(MockLLM(), LLMCache(tmp_db), model="groq/llama-3.3-70b")
        assert clm.model == "groq/llama-3.3-70b"
