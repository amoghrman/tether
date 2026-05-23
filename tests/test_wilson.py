"""Tests for Wilson score confidence intervals."""

from __future__ import annotations

import math

import pytest

from evals.stats import intervals_overlap, wilson_ci


class TestWilsonCI:
    def test_known_value_10_of_100(self):
        """Wilson CI for 10 successes out of 100 trials.

        Reference: scipy.stats.proportion_confint(10, 100, alpha=0.05, method='wilson')
        Expected approximately (0.0551, 0.1762).
        """
        lower, upper = wilson_ci(10, 100)
        assert abs(lower - 0.0551) < 0.002, f"lower={lower:.4f}"
        assert abs(upper - 0.1762) < 0.002, f"upper={upper:.4f}"

    def test_known_value_50_of_100(self):
        """Wilson CI for 50/100 — symmetric around 0.5."""
        lower, upper = wilson_ci(50, 100)
        # Should be approximately (0.404, 0.596)
        assert abs(lower - 0.404) < 0.002
        assert abs(upper - 0.596) < 0.002
        # Must be symmetric
        assert abs((0.5 - lower) - (upper - 0.5)) < 1e-10

    def test_zero_successes(self):
        lower, upper = wilson_ci(0, 100)
        assert lower == pytest.approx(0.0, abs=1e-6)
        assert upper > 0.0  # upper bound is non-zero (we don't know it's exactly 0)
        assert upper < 0.05  # should be small

    def test_all_successes(self):
        lower, upper = wilson_ci(100, 100)
        assert upper == pytest.approx(1.0, abs=1e-6)
        assert lower > 0.95

    def test_zero_trials(self):
        lower, upper = wilson_ci(0, 0)
        assert lower == 0.0
        assert upper == 1.0

    def test_bounds_in_zero_one(self):
        for n in [5, 10, 50, 100, 1000]:
            for k in [0, 1, n // 2, n]:
                lo, hi = wilson_ci(k, n)
                assert 0.0 <= lo <= 1.0, f"lower={lo} out of range for k={k},n={n}"
                assert 0.0 <= hi <= 1.0, f"upper={hi} out of range for k={k},n={n}"
                assert lo <= hi

    def test_wider_than_zero_width(self):
        """CI should always have positive width for 0 < k < n."""
        lo, hi = wilson_ci(5, 100)
        assert hi > lo

    def test_90_ci_narrower_than_95(self):
        lo95, hi95 = wilson_ci(20, 100, confidence=0.95)
        lo90, hi90 = wilson_ci(20, 100, confidence=0.90)
        assert (hi90 - lo90) < (hi95 - lo95)

    def test_naive_vs_wilson_difference_at_small_n(self):
        """Wilson should give meaningfully different result from naive at n=20."""
        n, k = 20, 2
        p_hat = k / n
        # Naive: p_hat ± 1.96*sqrt(p*(1-p)/n)
        naive_margin = 1.96 * math.sqrt(p_hat * (1 - p_hat) / n)
        naive_lower = max(0, p_hat - naive_margin)

        lo_w, _ = wilson_ci(k, n)
        # Wilson lower should differ from naive lower (not equal)
        assert abs(lo_w - naive_lower) > 0.005


class TestIntervalsOverlap:
    def test_overlapping(self):
        assert intervals_overlap((0.1, 0.3), (0.2, 0.4)) is True

    def test_non_overlapping(self):
        assert intervals_overlap((0.1, 0.2), (0.3, 0.4)) is False

    def test_touching_edge(self):
        # Intervals that share exactly one point count as overlapping
        assert intervals_overlap((0.1, 0.3), (0.3, 0.5)) is True

    def test_contained(self):
        assert intervals_overlap((0.2, 0.4), (0.1, 0.5)) is True
