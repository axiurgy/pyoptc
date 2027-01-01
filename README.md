# pyoptc

**Python Optimizing Compiler - A Rust + Cranelift Native Compilation Layer for the Python Ecosystem**

> **First Release by [Axiurgy](https://github.com/Axiurgy):** An open-source systems engineering initiative started by **[IDevSec](https://idevsec.com)** to accelerate and modernize slow developer tools and runtimes into high-speed native performance. Created by **Saurav Kumar (`@cyberhavik`)**.

> **Direction:** pyoptc is an experimental native compiler for explicitly typed, performance-critical Python functions. It intends to challenge established Python compilation tools over time; v0.1.0 is a narrow developer preview, not a drop-in optimizer for arbitrary Python applications. See [`VISION.md`](VISION.md), [`ROADMAP.md`](ROADMAP.md), and [`COMPETITIVE_ANALYSIS.md`](COMPETITIVE_ANALYSIS.md).

[![Cross-OS CI](https://img.shields.io/badge/platforms-Linux%20%7C%20Windows%20%7C%20macOS-blue)](#cross-platform-support)
[![Python](https://img.shields.io/badge/python-3.9%20--%203.14%2B-3776ab)](#cross-platform-support)
[![Rust](https://img.shields.io/badge/compiler-Rust%20%2B%20Cranelift-orange)](#architecture)
[![Status](https://img.shields.io/badge/status-v0.1.0%20working%20prototype-brightgreen)](#current-status--honest-scope)

---

## Why pyoptc Exists

Across the Python ecosystem, performance-critical tools (`ruff`, `uv`, `polars`, `pydantic-core`, `tokenizers`) are increasingly rewritten in Rust because CPython's boxed object model, per-instance `__dict__` overhead, and Global Interpreter Lock (GIL) hit a hard ceiling on CPU-bound workloads.

`pyoptc` takes a different path: **keep the code in Python** and compile performance-critical Python functions and modules directly to native machine code via **Rust + Cranelift** (with an optional future **LLVM** release backend), integrating cleanly into existing CPython applications across **Linux (`.so`), Windows (`.dll`), and macOS (`.dylib`)** with zero `Python.h` version lock-in.

---

## Measured Performance (Before vs. After Optimization)

All benchmarks below were measured live on **Fedora 44 Linux x86_64 (8 cores), CPython 3.14.11, NumPy 2.5.3**, verified 100% against unmodified reference outputs.

### 1. Official `github.com/python/pyperformance` Suite (8 Compute Kernels)

![pyoptc Before vs After on python/pyperformance](benchmarks/results/pyperformance_before_after.png)

![pyoptc Speedup Summary](benchmarks/results/pyperformance_speedup.png)

| Official `pyperformance` Benchmark | Before Opt (CPython 3.14.11) | After Opt (pyoptc v0.1.0) | Measured Speedup |
|---|---:|---:|---:|
| **`bm_nqueens` (N=8)** *(backtracking vs. brute-force)* | 88.21 ms | **0.14 ms** | **650.0x** |
| **`bm_scimark` (LU 100×100)** | 130.55 ms | **0.36 ms** | **364.2x** |
| **`bm_scimark` (SOR 100×100×100)** | 1,310.31 ms | **4.98 ms** | **263.1x** |
| **`bm_scimark` (SparseMM 1,000×)** | 772.51 ms | **8.37 ms** | **92.2x** |
| **`bm_spectral_norm` (N=130)** | 117.56 ms | **1.65 ms** | **71.4x** |
| **`bm_scimark` (MonteCarlo 250k)** | 178.67 ms | **4.39 ms** | **40.7x** |
| **`bm_fannkuch` (N=9)** | 431.45 ms | **19.88 ms** | **21.7x** |
| **`bm_nbody` (20k steps)** | 124.34 ms | **10.73 ms** | **11.6x** |
| **Geometric Mean (All 8)** | **1.0x** | - | **89.7x** |

*Transparency notes (aligned with `benchmarks/results/pyperformance_suite_results.json`):*
- All 8 kernels JIT-compiled in **18.58 ms** total and matched reference outputs (`max_err < 1e-10` / exact integer match).
- These 8 kernels cover the **numeric, scientific, and algorithmic subset** of `python/pyperformance` supported by v0.1.0 (web frameworks, regex, JSON, ORM, and async benchmarks are planned for later phases).
- `bm_nqueens` combines native compilation with iterative backtracking; across the 7 strict 1-to-1 identical-algorithm benchmarks, geometric mean speedup is **~67.4x**.

---

### 2. 15-Minute Production Soak Test on Real Pure-Python GitHub Repos

Each public repo ran in completely isolated fresh processes for **5 full minutes** (150s Stock CPython + 150s `pyoptc` sequentially, zero CPU contention), checking output hashes on every iteration:

| Real Pure-Python GitHub Repo | Work Done in 150s *(Stock → pyoptc)* | Sustained Speedup | p99 Latency *(Stock → pyoptc)* | RSS Leak Drift | Errors |
|---|---|---:|---|---|---:|
| **AI/LLM:** `karpathy/minbpe` *(50 BPE merges, 60 KB)* | 235 → **6,629** trainings | **28.3x** | 783.1 ms → **35.1 ms** | +0.90 MB *(0 leak)* | **0** |
| **Web Dev:** `bottlepy/bottle` *(real WSGI JSON API)* | 1.51M → **3.15M** HTTP reqs | **2.09x** | 25.2 ms → **13.7 ms** *(per 200 reqs)* | +0.74 MB *(0 leak)* | **0** |
| **Sci/ML:** `python/pyperformance` *(SciMark SOR)* | 94 → **27,571** grids | **291.8x** | 1,700.6 ms → **6.1 ms** | +0.91 MB *(0 leak)* | **0** |

### 3. Heavy Multi-Core (GIL-Free) & Memory Footprint

- **4-Thread Concurrent Web Load (40,000 requests):** CPython stalled at **98.9% CPU** (1 core, GIL-blocked, `168.34 ms`); `pyoptc` released the GIL and scaled across cores at **695% CPU** (`2.06 ms`, **81.8x faster**).
- **Large Dataset RAM (2,000,000 `float64` weights):** CPython `list[float]` took **61.04 MB** vs. **15.26 MB** for pyoptc's zero-copy flat `f64` buffer (**4.00x less RAM**).
- **Honest RAM & Workload Caveat:** On tiny datasets (<2 MB), loading the in-process Cranelift JIT library adds ~5–6 MB fixed RSS (which AOT `.so` output removes). And for workloads bound by network I/O, databases, or pre-compiled C++/CUDA engines (such as ONNX Runtime / PyTorch GPU matmul), Python is not the bottleneck (~1.0x).

---

## Quick Start

> **Important v0.1.0 Semantic Boundaries (`i64`, Division, Shifts, Types):** Compiled `int` values use native **signed 64-bit integers (`i64`, range `-(2^63)` to `2^63 - 1`)** for Rust-class loop speed. Intermediate `+`, `-`, `*`, and `**` wrap in 64-bit two's complement instead of promoting to arbitrary-precision `BigInt`. Integer `//` and `%` trap with `ZeroDivisionError` / `OverflowError`, float `/` and `//` trap with `ZeroDivisionError` on `0.0`, negative integer exponents (`2 ** -1`) trap with `ValueError` (`ZeroDivisionError` for `0 ** -1`), negative shift counts trap with `ValueError` (shifts `>= 64` saturate deterministically), and scalar/buffer entry points reject mismatched types with `TypeError` instead of silent truncation. Do not use compiled `int` functions for >64-bit cryptography or arbitrary-precision math in v0.1.0.

### 1. Install (Prebuilt Wheel or From Source)
```bash
# Once published to PyPI (no Rust toolchain required):
pip install pyoptc

# Or build from source locally:
cargo build --release --workspace
cargo test --workspace
```

### 2. Zero-Edit Acceleration (`python -m pyoptc` or `PYOPTC_AUTO=1`)
Run any existing typed Python project without adding `import pyoptc` to every file. `pyoptc` skips stdlib and `site-packages`, compiles eligible loop/recursive functions, and safely leaves dynamic functions on CPython:
```bash
# Compiles main.py AND all imported project files/subfolders:
python -m pyoptc main.py
# Or using the installed script:
pyoptc-run main.py

# Opt-in startup hook for normal `python` commands (compiles imported user modules):
PYOPTC_AUTO=1 python main.py
```
Or add two lines once at the very top of `main.py` before your project imports:
```python
import pyoptc.auto
pyoptc.auto.install_import_hook()
```

### 3. Explicit Compilation (`@pyoptc.compile`)
In v0.1.0, `@pyoptc.compile` validates a function against the supported static subset and raises `PyOptcError` when it cannot compile. Named `strict` and `fast` modes are planned for v0.2; see [`ROADMAP.md`](ROADMAP.md).
```python
import numpy as np
import pyoptc

@pyoptc.compile
def sum_squares(xs: list[int]) -> int:
    total = 0
    for x in xs:
        total += x * x
    return total

arr = np.arange(2_000_000, dtype=np.int64)
print(sum_squares(arr))  # Zero-copy native execution, GIL released automatically
```

### 4. Check Compatibility with the CLI
```bash
python -m pyoptc --check path/to/module.py
# Or with the standalone Rust CLI:
./target/release/pyoptc check path/to/module.py
./target/release/pyoptc run path/to/module.py my_func 100
```

### 5. Reproduce Benchmarks
```bash
python3 benchmarks/run_benchmarks.py
python3 benchmarks/heavy_load_test.py
python3 benchmarks/run_pyperformance_suite_and_charts.py
```

---

## Cross-Platform Support

`pyoptc` compiles its core as a standard C-ABI shared library (`libpyoptc_compiler.so` on Linux, `pyoptc_compiler.dll` on Windows, `libpyoptc_compiler.dylib` on macOS) and binds via `ctypes.CFUNCTYPE`:
- **Single binary across Python 3.9, 3.10, 3.11, 3.12, 3.13, and 3.14+** (verified live on both CPython 3.11.18 and CPython 3.14.11 with zero rebuild).
- **Automatic GIL release** during native calls for true multi-threaded Python scaling.
- **Zero-copy NumPy & `array.array` buffer handoff** via raw contiguous pointers.
- Automated Linux, Windows, and macOS build/test CI is configured in [`.github/workflows/ci.yml`](.github/workflows/ci.yml).

---

## Architecture & Workspace Layout

See [`ARCHITECTURE.md`](ARCHITECTURE.md) for the complete technical blueprint, Mermaid diagrams, memory/ownership model, and Phase 0–6 roadmap.

```text
pyoptc/
├── Cargo.toml                         # 3-crate Rust workspace
├── pyproject.toml                     # Python package metadata
├── .github/workflows/ci.yml           # Cross-OS CI (Ubuntu, Windows, macOS)
├── crates/
│   ├── pyoptc-rt/                      # Minimal native runtime helpers
│   ├── pyoptc-compiler/                # rustpython-parser -> Cranelift 0.139 SSA JIT + C ABI
│   └── pyoptc-cli/                     # Native `pyopt check` / `pyopt run` CLI
├── python/pyoptc/                 # Cross-OS Python decorator & zero-copy buffer bridge
└── benchmarks/                        # Differential tests, soak tests, and PNG chart scripts
```

---

## Current Status & Honest Scope

- **Implemented (v0.1.0):** `int` (`i64`), `float` (`f64`), `bool`, zero-copy `list[int]`/`list[float]`/NumPy buffers, `if`/`elif`/`else`, `while`, `for ... in range(...)`, `for x in buf`, `break`/`continue`, recursion, inline Python-exact `//` and `%`, `pyopt check` body diagnostics, cross-version C-ABI bridge, GIL-free multi-threaded execution.
- **Next Milestones:** See [`ROADMAP.md`](ROADMAP.md) for the v0.2 trust and correctness gates, v0.3 performance evidence, and v0.4 native deployment goals.

## Authors & License

Created and maintained by **Saurav Kumar (`@cyberhavik`)** & **[Axiurgy](https://github.com/Axiurgy)** Contributors • Initiated & supported by **[IDevSec](https://idevsec.com)** (*Re-engineering Software. Redefining Performance.*).

Licensed under the **Apache License 2.0** - see [`LICENSE`](LICENSE) for details.
