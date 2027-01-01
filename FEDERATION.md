# Ecosystem Federation & Cross-Runtime Integration

pyoptc is designed to federate cleanly across the **existing Python ecosystem** - connecting multiple Python versions, operating systems, scientific buffer providers, and native backends through a single stable boundary.

## 1. Cross-Version Python Federation (CPython 3.9 – 3.14+)
Instead of binding to version-locked CPython internal structs, pyoptc exposes a version-independent C ABI (`pyopt_compile_source`, `pyopt_check_source`, `pyopt_get_fn_ptr`, `pyopt_engine_free`).
- **One native library binary** serves CPython 3.9, 3.10, 3.11, 3.12, 3.13, and 3.14+ (verified live on both CPython 3.11.18 and CPython 3.14.11).
- Works identically inside system Python, `venv`, `uv`, and Conda environments.

## 2. Cross-OS Binary Federation
| Platform | Shared Library Artifact | CI Target |
|---|---|---|
| **Linux** (`x86_64` / `aarch64`) | `libpyoptc_compiler.so` | `ubuntu-latest` |
| **Windows** (`x86_64`) | `pyoptc_compiler.dll` | `windows-latest` |
| **macOS** (`x86_64` / Apple Silicon) | `libpyoptc_compiler.dylib` | `macos-latest` |

## 3. Zero-Copy Data Federation (NumPy, `array.array`, Buffers)
pyoptc never forces library authors to adopt proprietary container types:
- **NumPy (`np.ndarray`):** C-contiguous `int64` / `float64` arrays pass raw `(ptr, len)` zero-copy into native Cranelift loops.
- **Python Stdlib (`array.array`):** Typecodes `'q'` (`int64`) and `'d'` (`float64`) pass zero-copy via `buffer_info()`.
- **Fallback:** Plain Python `list[int]` / `list[float]` automatically marshal into contiguous buffers cleanly.

## 4. Multi-Backend Compiler Federation (Cranelift + Optional LLVM)
Both native backends share the exact same Rust frontend, type checker, and Typed SSA IR:
- **Cranelift (default):** Pure Rust, millisecond JIT compile times, zero C++ toolchain required.
- **LLVM (Phase 5, `--features llvm`):** Optional AOT release backend for maximum SIMD auto-vectorization and LTO parity with `rustc -O`.

## 5. Web & AI Framework Integration
- **Web Frameworks (`Bottle`, `Flask`, `FastAPI`, `Django`):** Decorate CPU-bound handlers (`@pyoptc.compile`) for GIL-free multi-threaded execution without changing routers, ORMs, or middleware.
- **AI / LLM Pipelines (`minbpe`, RAG, data loaders):** Compile pure-Python tokenization, chunking, similarity search, and pre/post-processing loops natively while handing zero-copy buffers directly to NumPy/PyTorch/ONNX.

## 6. Axiurgy & IDevSec

`pyoptc` is the first release from **[Axiurgy](https://github.com/Axiurgy)**, an open-source systems engineering initiative started by **[IDevSec](https://idevsec.com)** to accelerate slow developer tools and runtimes into native performance. Created and maintained by **Saurav Kumar (`@cyberhavik`)**.
