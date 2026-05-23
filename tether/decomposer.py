"""Claim decomposition: breaks LLM output into atomic factual claims."""

from __future__ import annotations

import json
import logging
import re

from tether.llm import LLMClient, MockLLM
from tether.types import Claim

logger = logging.getLogger(__name__)

_DECOMPOSE_PROMPT = """\
Break the following text into atomic factual claims. Each claim should be a single standalone \
factual statement that can be verified independently. Return ONLY a JSON array of strings with \
no other text or markdown. Do not include opinions, questions, or meta-commentary.

Text: {text}"""

_STRIP_CODE_FENCE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)


def _parse_claims_json(raw: str) -> list[str]:
    """Parse a JSON array from potentially messy LLM output.

    Strips markdown code fences and surrounding whitespace before parsing.
    Raises ValueError on unrecoverable parse failure.
    """
    text = raw.strip()
    # Strip code fences
    fence_match = _STRIP_CODE_FENCE.search(text)
    if fence_match:
        text = fence_match.group(1).strip()
    # Find first '[' and last ']' to handle preamble text
    start = text.find("[")
    end = text.rfind("]")
    if start == -1 or end == -1:
        raise ValueError(f"No JSON array found in: {raw[:200]!r}")
    text = text[start : end + 1]
    parsed = json.loads(text)
    if not isinstance(parsed, list):
        raise ValueError(f"Expected JSON array, got {type(parsed)}")
    return [str(item) for item in parsed if isinstance(item, str) and item.strip()]


def _find_span(claim_text: str, original: str) -> tuple[int, int]:
    """Find the character span of a claim within the original text.

    Uses exact substring match first, then falls back to longest common
    subsequence of words (fuzzy match for paraphrased claims).
    """
    idx = original.find(claim_text)
    if idx != -1:
        return (idx, idx + len(claim_text))

    # Fuzzy: find the window of original text that best overlaps with claim words
    claim_words = set(claim_text.lower().split())
    if not claim_words:
        return (0, 0)

    words_orig = original.split()
    best_start = 0
    best_score = -1
    window = max(1, len(claim_text.split()))

    for i in range(len(words_orig)):
        window_words = set(" ".join(words_orig[i : i + window]).lower().split())
        score = len(claim_words & window_words)
        if score > best_score:
            best_score = score
            best_start = i

    # Reconstruct char offset from word index
    char_offset = sum(len(w) + 1 for w in words_orig[:best_start])
    window_text = " ".join(words_orig[best_start : best_start + window])
    return (char_offset, char_offset + len(window_text))


class ClaimDecomposer:
    """Decomposes free-form LLM text into atomic verifiable claims."""

    def __init__(self, llm: LLMClient | MockLLM | None = None) -> None:
        """
        Args:
            llm: LLM client for decomposition. Defaults to LLMClient().
        """
        self._llm = llm or LLMClient()
        self._max_retries = 2

    def decompose(self, text: str) -> list[Claim]:
        """Break text into a list of atomic factual Claims with char-offset spans.

        Retries up to self._max_retries times on JSON parse failure.

        Args:
            text: The LLM-generated answer to decompose.

        Returns:
            List of Claim objects with text and span fields.
        """
        if not text.strip():
            return []

        prompt = _DECOMPOSE_PROMPT.format(text=text)
        last_error: Exception | None = None

        for attempt in range(self._max_retries + 1):
            try:
                raw = self._llm.complete(prompt)
                claim_texts = _parse_claims_json(raw)
                break
            except (ValueError, json.JSONDecodeError) as e:
                last_error = e
                logger.warning("Claim parse attempt %d/%d failed: %s", attempt + 1, self._max_retries + 1, e)
                if attempt == self._max_retries:
                    logger.error("All claim parse attempts failed. Treating full text as one claim.")
                    return [Claim(text=text.strip(), span=(0, len(text)))]
        else:
            return [Claim(text=text.strip(), span=(0, len(text)))]

        claims = []
        for ct in claim_texts:
            span = _find_span(ct, text)
            claims.append(Claim(text=ct, span=span))

        logger.debug("Decomposed %d chars into %d claims", len(text), len(claims))
        return claims
