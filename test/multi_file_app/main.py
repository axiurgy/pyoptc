"""Sample entry script with ZERO `import pyoptc` statements.

Run without pyoptc:
  python3 test/multi_file_app/main.py

Run with pyoptc:
  PYTHONPATH=python python3 -m pyoptc test/multi_file_app/main.py
"""

from __future__ import annotations

import time
import kernels


def main_loop(n: int) -> int:
    acc = 0
    for i in range(n):
        acc += i * i
    return acc


if __name__ == "__main__":
    t0 = time.perf_counter()
    res_mod = kernels.heavy_sum(2_000_000)
    t_mod = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    res_main = main_loop(2_000_000)
    t_main = (time.perf_counter() - t1) * 1000.0

    print(f"kernels.heavy_sum type: {type(kernels.heavy_sum).__name__} | time={t_mod:.2f} ms | out={res_mod}")
    print(f"main_loop         type: {type(main_loop).__name__} | time={t_main:.2f} ms | out={res_main}")
