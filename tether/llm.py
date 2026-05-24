"""LiteLLM wrapper and MockLLM for testing."""

from __future__ import annotations

import logging
import os
from typing import Iterator

import litellm
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

logger = logging.getLogger(__name__)

# Suppress litellm's own verbose logging unless explicitly enabled
litellm.suppress_debug_info = True


class LLMClient:
    """Provider-agnostic LLM client backed by litellm.

    Supports any model string that litellm recognizes (e.g. "groq/llama-3.3-70b-versatile",
    "openai/gpt-4o", "anthropic/claude-3-5-sonnet-20241022").
    """

    def __init__(
        self,
        model: str = "groq/llama-3.3-70b-versatile",
        temperature: float = 0.0,
        api_key: str | None = None,
        max_tokens: int = 2048,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        # Allow explicit key; otherwise litellm reads from env (GROQ_API_KEY etc.)
        self._api_key = api_key or self._resolve_api_key(model)

    def _resolve_api_key(self, model: str) -> str | None:
        """Resolve API key from environment variables based on provider prefix."""
        provider = model.split("/")[0].upper() if "/" in model else "OPENAI"
        env_var = f"{provider}_API_KEY"
        return os.environ.get(env_var)

    @staticmethod
    def _is_daily_limit(exc: Exception) -> bool:
        """Return True if this 429 is a daily/monthly token cap (not retryable)."""
        msg = str(exc).lower()
        return "tokens per day" in msg or "tpd" in msg or "per day" in msg

    @retry(
        retry=retry_if_exception(lambda e: not LLMClient._is_daily_limit(e)),
        wait=wait_exponential(multiplier=1, min=2, max=60),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    def complete(self, prompt: str, system: str | None = None) -> str:
        """Send a prompt to the LLM and return the text response.

        Args:
            prompt: The user message content.
            system: Optional system prompt.

        Returns:
            The model's text response.

        Raises:
            litellm.RateLimitError: Immediately on daily quota exhaustion.
                After 3 retries with exponential backoff on per-minute limits.
        """
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        kwargs: dict = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if self._api_key:
            kwargs["api_key"] = self._api_key

        logger.debug("LLM call: model=%s, prompt_len=%d", self.model, len(prompt))
        response = litellm.completion(**kwargs)
        text = response.choices[0].message.content or ""
        logger.debug("LLM response length: %d chars", len(text))
        return text


class MockLLM:
    """Deterministic mock LLM for unit tests — no API calls, no network.

    Responses are keyed by substring match against the prompt.
    Falls back to a default response if no key matches.
    """

    def __init__(self, responses: dict[str, str] | None = None) -> None:
        """
        Args:
            responses: Dict mapping prompt substrings to canned responses.
        """
        self._responses: dict[str, str] = responses or {}
        self._default = '["The sky is blue.", "Water is composed of hydrogen and oxygen."]'
        self._call_log: list[str] = []

    def complete(self, prompt: str, system: str | None = None) -> str:
        """Return a canned response based on prompt content.

        Checks each key in self._responses for substring membership in the prompt.
        """
        self._call_log.append(prompt)
        for key, response in self._responses.items():
            if key.lower() in prompt.lower():
                return response
        return self._default

    @property
    def call_count(self) -> int:
        """Number of times complete() was called."""
        return len(self._call_log)

    def reset(self) -> None:
        """Clear call history."""
        self._call_log.clear()
