"""Differential correctness tests and real benchmarks: CPython vs pyoptc (Cranelift native)."""

from __future__ import annotations

import argparse
import os
import platform
import statistics
import sys
import time
from pathlib import Path

# Allow running directly from repo root without editable install
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))

import pyoptc  # noqa: E402

try:
    import numpy as np
except ImportError:
    np = None


# ---- Benchmark & differential test workloads ----

def sum_squares_range_py(n: int) -> int:
    total = 0
    for i in range(n):
        total += i * i
    return total


def count_primes_py(limit: int) -> int:
    count = 0
    for n in range(2, limit):
        is_prime = True
        d = 2
        while d * d <= n:
            if n % d == 0:
                is_prime = False
                break
            d += 1
        if is_prime:
            count += 1
    return count


def neg_divmod_py(a: int, b: int) -> int:
    return (a // b) * 1000 + (a % b)


def sum_squares_buf_py(xs: list[int]) -> int:
    total = 0
    for x in xs:
        total += x * x
    return total


def dot_product_py(a: list[float], b: list[float]) -> float:
    total = 0.0
    n = len(a)
    for i in range(n):
        total += a[i] * b[i]
    return total


# Compile native Cranelift versions
sum_squares_range_opt = pyoptc.compile(sum_squares_range_py)
count_primes_opt = pyoptc.compile(count_primes_py)
neg_divmod_opt = pyoptc.compile(neg_divmod_py)
sum_squares_buf_opt = pyoptc.compile(sum_squares_buf_py)
dot_product_opt = pyoptc.compile(dot_product_py)


def bench(fn, *args, repeats: int = 5) -> float:
    # Warm-up
    fn(*args)
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn(*args)
        samples.append(time.perf_counter() - t0)
    return statistics.median(samples)


def run_differential_tests() -> None:
    print("== Running Differential Correctness Tests (CPython vs pyoptc) ==")
    for n in (0, 1, 10, 1_000):
        assert sum_squares_range_py(n) == sum_squares_range_opt(n)

    for limit in (2, 10, 100, 1_000):
        assert count_primes_py(limit) == count_primes_opt(limit)

    for a in (-17, -7, -6, 0, 6, 7, 17):
        for b in (-5, -2, 2, 5):
            assert neg_divmod_py(a, b) == neg_divmod_opt(a, b), f"mismatch for {a}, {b}"

    small_ints = [1, -2, 3, 4, -5, 10]
    assert sum_squares_buf_py(small_ints) == sum_squares_buf_opt(small_ints)

    small_a = [1.5, -2.0, 3.25, 4.0]
    small_b = [2.0, 3.5, -1.0, 0.5]
    assert abs(dot_product_py(small_a, small_b) - dot_product_opt(small_a, small_b)) < 1e-12

    if np is not None:
        arr_i = np.arange(1, 1001, dtype=np.int64)
        assert sum_squares_buf_py(arr_i.tolist()) == sum_squares_buf_opt(arr_i)
        arr_a = np.linspace(0.0, 10.0, 1000, dtype=np.float64)
        arr_b = np.linspace(1.0, 5.0, 1000, dtype=np.float64)
        assert abs(float(np.dot(arr_a, arr_b)) - dot_product_opt(arr_a, arr_b)) < 1e-6

    print("PASS: All differential correctness checks matched CPython 100%.\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="Use smaller sizes for CI")
    args = parser.parse_args()

    print(f"OS:     {platform.system()} {platform.machine()}")
    print(f"Python: {platform.python_implementation()} {platform.python_version()}")
    print(f"Lib:    {pyoptc._get_backend().lib_path}\n")

    run_differential_tests()

    n_loop = 500_000 if args.quick else 5_000_000
    n_primes = 20_000 if args.quick else 100_000
    n_buf = 200_000 if args.quick else 2_000_000
    repeats = 3 if args.quick else 5

    print("== Benchmarks (Median Wall-Clock Time) ==")
    rows = []

    t_py = bench(sum_squares_range_py, n_loop, repeats=repeats)
    t_opt = bench(sum_squares_range_opt, n_loop, repeats=repeats)
    rows.append((f"sum_squares_range({n_loop:,})", t_py, t_opt))

    t_py = bench(count_primes_py, n_primes, repeats=repeats)
    t_opt = bench(count_primes_opt, n_primes, repeats=repeats)
    rows.append((f"count_primes({n_primes:,})", t_py, t_opt))

    if np is not None:
        arr_i = np.arange(n_buf, dtype=np.int64)
        list_i = arr_i.tolist()
        t_py = bench(sum_squares_buf_py, list_i, repeats=repeats)
        t_opt = bench(sum_squares_buf_opt, arr_i, repeats=repeats)
        rows.append((f"sum_squares_buf({n_buf:,} int64)", t_py, t_opt))

        arr_a = np.linspace(0.0, 1.0, n_buf, dtype=np.float64)
        arr_b = np.linspace(1.0, 2.0, n_buf, dtype=np.float64)
        list_a = arr_a.tolist()
        list_b = arr_b.tolist()
        t_py = bench(dot_product_py, list_a, list_b, repeats=repeats)
        t_opt = bench(dot_product_opt, arr_a, arr_b, repeats=repeats)
        rows.append((f"dot_product({n_buf:,} float64)", t_py, t_opt))

    print(f"{'Workload':<34} {'CPython':>12} {'pyoptc':>12} {'Speedup':>10}")
    print("-" * 72)
    for name, tp, to in rows:
        speedup = tp / to if to > 0 else float("inf")
        print(f"{name:<34} {tp*1000:>9.2f} ms {to*1000:>9.2f} ms {speedup:>9.1f}x")


if __name__ == "__main__":
    main()
