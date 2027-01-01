# Frequently Asked Questions (FAQ)

## 1. What is pyoptc's end goal?
pyoptc aims to serve as a **drop-in internal native compilation layer for the Python ecosystem** - letting Python libraries, AI/ML pipelines, scientific tools, and web backends run at Rust-class CPU speed and low RAM **without rewriting Python projects in Rust or C++**.

## 2. Does pyoptc replace CPython or fork `python/cpython`?
No. pyoptc runs **inside standard CPython (3.9 – 3.14+)** via a cross-platform C ABI (`libpyoptc_compiler.so` on Linux, `pyoptc_compiler.dll` on Windows, `libpyoptc_compiler.dylib` on macOS). You keep 100% of PyPI (`NumPy`, `PyTorch`, `FastAPI`, `Django`, `Bottle`).

## 3. Why doesn't it need `Python.h` or rebuilds for every Python version?
pyoptc exposes a minimal C ABI loaded via Python's built-in `ctypes.CFUNCTYPE`. One compiled binary works across **Python 3.9, 3.10, 3.11, 3.12, 3.13, and 3.14+** (verified live on both CPython 3.11.18 and CPython 3.14.11 without rebuilding) and automatically releases the CPython GIL during native calls.

## 4. What workloads actually get faster - and what workloads don't?
- **Huge gains (10x – 300x+):** Pure-Python CPU loops, math, scientific solvers, AI/LLM tokenizers (`karpathy/minbpe`: **28.3x**), RAG vector search (**64.2x**), fused pixel/array loops (**6.2x faster than NumPy** on 1080p LAB color transfer), and multi-threaded CPU handlers (**81.8x** via GIL release).
- **Moderate gains (2x – 8x):** Web backends like `bottlepy/bottle` (**2.09x** end-to-end across 3.15M WSGI requests) where HTTP routing and JSON serialization still run in Python.
- **No change (~1.0x):** Network/database I/O waits and pre-compiled C++/CUDA neural networks (e.g., ONNX Runtime / PyTorch GPU matmul), where Python is not the bottleneck.

## 5. How does pyoptc handle memory and Garbage Collection?
Compiled native functions use **unboxed CPU values** (`i64`, `f64`, `u8`) and **zero-copy contiguous buffers** (`Vec<T>` / NumPy `ndarray` / `array.array`) with zero per-element heap boxing - cutting 2M-element array RAM by **4.00x** (`61.04 MB → 15.26 MB`). In 15-minute production soak tests (49,971 runs, 3.15M HTTP requests), RSS drift stayed under 1 MB with zero memory leaks.

## 6. How does pyoptc compare to Cython, Numba, Codon, and Mojo?
- **vs. Cython:** No C/C++ compiler toolchain required on end-user machines, pure-Rust Cranelift backend, explicit boxing diagnostics (`pyoptc check`).
- **vs. Numba:** No heavy LLVM C++ dependency required in v1; compiles in milliseconds via pure-Rust Cranelift (optional LLVM planned for Phase 5).
- **vs. Codon / Mojo:** Designed from Day 1 as a drop-in internal tool inside standard CPython and PyPI rather than a separate standalone language ecosystem.

## 7. What Python features are supported in v0.1.0?
`int` (`i64`), `float` (`f64`), `bool`, zero-copy `list[int]`/`list[float]`/NumPy buffers, `if`/`elif`/`else`, `while`, `for ... in range(...)`, `for x in buf`, `break`/`continue`, recursion, inline Python-exact `//` and `%`, and `pyoptc check` body validation. Flat classes, strings, dicts, exceptions, and AOT `.so`/`.pyd` output are on the [`ROADMAP.md`](ROADMAP.md).

## 8. Do users have to add `import pyoptc` to every file?
No. After `pip install pyoptc`, you have three ways to use it:
- **Zero-edit runner:** Run `python -m pyoptc main.py` (or `pyoptc-run main.py`) to compile eligible loop/recursive typed functions in `main.py` and all imported project files automatically.
- **Opt-in startup hook:** Run `PYOPTC_AUTO=1 python main.py` (or put `import pyoptc.auto; pyoptc.auto.install_import_hook()` once at the top of `main.py`) to auto-compile imported user modules while skipping stdlib and `site-packages`.
- **Explicit strict mode:** Add `import pyoptc` and `@pyoptc.compile` only on specific functions where you want strict fail-closed validation. Run `python -m pyoptc --help` or `pyoptc --help` anytime for quick reference.
