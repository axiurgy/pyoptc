# pyoptc Quickstart

Get pyoptc compiling Python functions to native CPU machine code in under 2 minutes.

> **Semantic Note (`i64` vs. `BigInt`):** In v0.1.0, compiled `int` parameters and arithmetic run as native **signed 64-bit `i64`** (`-(2^63)` to `2^63 - 1`). Intermediate `+`, `-`, `*`, and `**` wrap in 64-bit two's complement rather than promoting to arbitrary-precision Python `int`, while `//` and `%` raise `ZeroDivisionError` / `OverflowError`.

## 1. Install
```bash
# Prebuilt wheel (no Rust required once published to PyPI):
pip install pyoptc

# Or build locally from source (requires Rust stable + Python 3.9 - 3.14+):
cargo build --release --workspace
cargo test --workspace
```
This builds `target/release/libpyoptc_compiler.so` (Linux), `pyoptc_compiler.dll` (Windows), or `libpyoptc_compiler.dylib` (macOS), plus the `target/release/pyoptc` CLI.

## 2. Zero-Edit Usage (No `import pyoptc` Needed)
Run any existing script or multi-file project directly:
```bash
# Accelerates main.py and all imported project modules/subfolders:
PYTHONPATH=python python3 -m pyoptc main.py

# Or activate the opt-in import hook on normal `python` commands:
PYOPTC_AUTO=1 python3 main.py
```
If you prefer normal `python3 main.py` without `PYOPTC_AUTO=1`, add `import pyoptc.auto; pyoptc.auto.install_import_hook()` once at the top of `main.py` before your other imports.

## 3. Explicit `@pyoptc.compile` Mode
```python
import sys
sys.path.insert(0, "python")

import numpy as np
import pyoptc

@pyoptc.compile
def dot_product(a: list[float], b: list[float]) -> float:
    total = 0.0
    n = len(a)
    for i in range(n):
        total += a[i] * b[i]
    return total

a = np.linspace(0.0, 1.0, 2_000_000, dtype=np.float64)
b = np.linspace(1.0, 2.0, 2_000_000, dtype=np.float64)
print(dot_product(a, b))
```

## 4. Validate & Run via CLI
```bash
./target/release/pyoptc check path/to/kernel.py
./target/release/pyoptc run path/to/kernel.py sum_squares_range 5000000
```

## 5. Run the Verification & Benchmark Suites
```bash
python3 benchmarks/run_benchmarks.py
python3 benchmarks/heavy_load_test.py
```
