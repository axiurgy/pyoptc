"""Side-by-side Before (CPython) vs. After (pyoptc) user benchmark."""

from __future__ import annotations

import array
import platform
import statistics
import time

import pyoptc


def sum_squares_py(n: int) -> int:
    total = 0
    for i in range(n):
        total += i * i
    return total


def dot_f64_py(a: list[float], b: list[float]) -> float:
    total = 0.0
    n = len(a)
    for i in range(n):
        total += a[i] * b[i]
    return total


def fib_py(n: int) -> int:
    if n <= 1:
        return n
    return fib_py(n - 1) + fib_py(n - 2)


sum_squares_opt = pyoptc.compile(sum_squares_py)
dot_f64_opt = pyoptc.compile(dot_f64_py)
fib_opt = pyoptc.compile(fib_py)


def _median_ms(fn, *args, rounds: int = 5) -> tuple[object, float]:
    out = fn(*args)  # warm-up
    times = []
    for _ in range(rounds):
        t0 = time.perf_counter()
        out = fn(*args)
        times.append((time.perf_counter() - t0) * 1000.0)
    return out, statistics.median(times)


def main() -> None:
    print(f"Python {platform.python_version()} ({platform.system()} {platform.machine()})")
    print(f"{'Workload':<30} {'Without pyoptc':>15} {'With pyoptc':>14} {'Speedup':>10}")
    print("-" * 73)

    a = array.array("d", [float(i % 97) * 0.1 for i in range(200_000)])
    b = array.array("d", [float(i % 89) * 0.2 for i in range(200_000)])

    cases = [
        ("sum_squares(500,000)", sum_squares_py, sum_squares_opt, (500_000,)),
        ("dot_f64(200,000 array)", dot_f64_py, dot_f64_opt, (a, b)),
        ("fib(30) recursive", fib_py, fib_opt, (30,)),
    ]

    for label, py_fn, opt_fn, args in cases:
        py_out, py_ms = _median_ms(py_fn, *args)
        opt_out, opt_ms = _median_ms(opt_fn, *args)
        if isinstance(py_out, float):
            assert abs(py_out - opt_out) < 1e-6, (py_out, opt_out)
        else:
            assert py_out == opt_out, (py_out, opt_out)
        speedup = py_ms / opt_ms if opt_ms > 0 else 0.0
        print(f"{label:<30} {py_ms:>12.2f} ms {opt_ms:>11.2f} ms {speedup:>9.1f}x")


if __name__ == "__main__":
    main()
