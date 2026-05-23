"""Statistical utilities for eval reporting."""

from __future__ import annotations

import math


def wilson_ci(successes: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    """Wilson score confidence interval for a proportion.

    Preferred over the naive normal approximation at small n or extreme p.
    Returns (lower, upper) bounds as fractions in [0, 1].

    Args:
        successes: Number of positive outcomes (e.g. unsupported claims).
        n: Total number of trials.
        confidence: Desired confidence level (default 0.95 for 95% CI).

    Returns:
        (lower, upper) tuple of floats in [0, 1].

    Reference:
        Wilson (1927). "Probable inference, the law of succession,
        and statistical inference." JASA 22(158):209-212.
    """
    if n == 0:
        return (0.0, 1.0)

    # z-score for the given confidence level
    alpha = 1.0 - confidence
    z = _probit(1.0 - alpha / 2.0)

    p_hat = successes / n
    z2 = z * z
    denominator = 1.0 + z2 / n
    center = (p_hat + z2 / (2 * n)) / denominator
    margin = (z / denominator) * math.sqrt(p_hat * (1.0 - p_hat) / n + z2 / (4 * n * n))

    lower = max(0.0, center - margin)
    upper = min(1.0, center + margin)
    return (lower, upper)


def intervals_overlap(ci_a: tuple[float, float], ci_b: tuple[float, float]) -> bool:
    """Return True if two confidence intervals overlap."""
    return ci_a[0] <= ci_b[1] and ci_b[0] <= ci_a[1]


def _probit(p: float) -> float:
    """Inverse normal CDF (probit function) — rational approximation (Abramowitz & Stegun).

    Accurate to ~4.5e-4. Sufficient for CI calculations.
    """
    if p <= 0.0:
        return float("-inf")
    if p >= 1.0:
        return float("inf")
    if p < 0.5:
        return -_probit(1.0 - p)
    t = math.sqrt(-2.0 * math.log(1.0 - p))
    c = [2.515517, 0.802853, 0.010328]
    d = [1.432788, 0.189269, 0.001308]
    num = c[0] + c[1] * t + c[2] * t * t
    den = 1.0 + d[0] * t + d[1] * t * t + d[2] * t * t * t
    return t - num / den
