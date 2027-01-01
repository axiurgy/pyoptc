"""Sample user module with ZERO `import pyoptc` statements."""

from __future__ import annotations


def heavy_sum(n: int) -> int:
    total = 0
    for i in range(n):
        total += (i * 3) ^ (i >> 2)
    return total
