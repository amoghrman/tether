"""SQLite-backed LLM call cache.

Every call is keyed by (model, SHA256(prompt)). Cached results are returned
immediately without hitting the API. This makes reruns free after the first pass.
"""

from __future__ import annotations

import hashlib
import logging
import sqlite3
from pathlib import Path

logger = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS llm_cache (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    model       TEXT NOT NULL,
    prompt_hash TEXT NOT NULL,
    prompt      TEXT NOT NULL,
    response    TEXT NOT NULL,
    created_at  DATETIME DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(model, prompt_hash)
);
CREATE INDEX IF NOT EXISTS idx_model_hash ON llm_cache(model, prompt_hash);
"""


def _hash_prompt(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


class LLMCache:
    """Thread-safe SQLite cache for LLM responses.

    Usage::
        cache = LLMCache("benchmarks_data/llm_cache.sqlite")
        hit = cache.get(model, prompt)
        if hit is None:
            response = llm.complete(prompt)
            cache.put(model, prompt, response)
    """

    def __init__(self, db_path: str | Path) -> None:
        self._path = Path(db_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self._path), check_same_thread=False)
        self._conn.executescript(_SCHEMA)
        self._conn.commit()
        logger.debug("LLMCache opened: %s", self._path)

    def get(self, model: str, prompt: str) -> str | None:
        """Return cached response or None if not cached."""
        h = _hash_prompt(prompt)
        cur = self._conn.execute(
            "SELECT response FROM llm_cache WHERE model=? AND prompt_hash=?",
            (model, h),
        )
        row = cur.fetchone()
        if row:
            logger.debug("Cache HIT: model=%s hash=%s...", model, h[:8])
            return row[0]
        logger.debug("Cache MISS: model=%s hash=%s...", model, h[:8])
        return None

    def put(self, model: str, prompt: str, response: str) -> None:
        """Store a response. Silently ignores duplicate inserts."""
        h = _hash_prompt(prompt)
        try:
            self._conn.execute(
                "INSERT OR IGNORE INTO llm_cache(model, prompt_hash, prompt, response) VALUES(?,?,?,?)",
                (model, h, prompt, response),
            )
            self._conn.commit()
        except sqlite3.Error as e:
            logger.warning("Cache write failed: %s", e)

    def size(self) -> int:
        """Return number of cached entries."""
        row = self._conn.execute("SELECT COUNT(*) FROM llm_cache").fetchone()
        return row[0] if row else 0

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> LLMCache:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class CachedLLM:
    """Wraps any LLM client (LLMClient or MockLLM) with transparent SQLite caching.

    If the (model, prompt) pair is in the cache, returns the cached response
    without calling the underlying LLM. Otherwise calls through and stores.
    """

    def __init__(self, llm: object, cache: LLMCache, model: str) -> None:
        """
        Args:
            llm: Any object with a .complete(prompt, system=None) -> str method.
            cache: LLMCache instance to read/write.
            model: Model identifier string used as the cache key.
        """
        self._llm = llm
        self._cache = cache
        self._model = model
        self.cache_hits = 0
        self.cache_misses = 0

    def complete(self, prompt: str, system: str | None = None) -> str:
        """Return cached response or call through to underlying LLM."""
        full_prompt = f"[SYS:{system}]\n{prompt}" if system else prompt
        cached = self._cache.get(self._model, full_prompt)
        if cached is not None:
            self.cache_hits += 1
            return cached
        self.cache_misses += 1
        response = self._llm.complete(prompt, system=system)
        self._cache.put(self._model, full_prompt, response)
        return response

    @property
    def model(self) -> str:
        return self._model
