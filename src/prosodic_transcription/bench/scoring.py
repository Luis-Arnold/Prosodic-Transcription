"""Accuracy, bootstrap confidence intervals and paired significance tests."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence

__all__ = ["accuracy", "bootstrap_ci", "mcnemar_p"]


def accuracy(correct: Sequence[bool]) -> float:
    """Fraction of correct answers; an unparsable answer counts as wrong."""
    if not correct:
        raise ValueError("No items to score")
    return sum(correct) / len(correct)


def bootstrap_ci(
    correct: Sequence[bool], *, samples: int = 2000, level: float = 0.95, seed: int = 0
) -> tuple[float, float]:
    """Percentile bootstrap confidence interval for accuracy."""
    if not correct:
        raise ValueError("No items to score")
    rng = random.Random(seed)
    n = len(correct)
    values = sorted(sum(correct[rng.randrange(n)] for _ in range(n)) / n for _ in range(samples))
    lo = values[int(((1 - level) / 2) * samples)]
    hi = values[min(samples - 1, int((1 - (1 - level) / 2) * samples))]
    return lo, hi


def mcnemar_p(a: Sequence[bool], b: Sequence[bool]) -> float:
    """Exact two-sided McNemar test for paired correctness of two conditions."""
    if len(a) != len(b):
        raise ValueError("Paired results must have the same length")
    only_a = sum(1 for x, y in zip(a, b, strict=True) if x and not y)
    only_b = sum(1 for x, y in zip(a, b, strict=True) if y and not x)
    n = only_a + only_b
    if n == 0:
        return 1.0
    k = min(only_a, only_b)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)
