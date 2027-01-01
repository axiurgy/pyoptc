# pyoptc Roadmap

**North Star:** Build a cross-platform internal native compilation & acceleration layer for the Python ecosystem - delivering Rust-class speed, GIL-free multi-core scaling, and low RAM without leaving Python.

- [x] **Phase 0–2 (v0.1.0 - Done):** 3-crate Rust workspace, `rustpython-parser`, Cranelift 0.139 SSA JIT, inline Python-exact `//` & `%`, zero-copy NumPy buffers, GIL-free `ctypes.CFUNCTYPE` cross-OS/cross-Python bridge, `pyoptc check`/`run` CLI, 8 official `pyperformance` benchmarks (90.5x geomean), 15-min production soak (0 errors, 0 leaks).
- [ ] **Phase 3 (Next - AOT `.so`/`.pyd` & Packaging):** Emit standalone AOT shared libraries via `cranelift-object` (eliminating the ~5–6 MB in-process JIT RAM footprint), optional no-GIL-drop fast-call path for sub-millisecond web handlers, and automated Linux/Windows/macOS release wheels.
- [ ] **Phase 4 (Low-RAM Data Structures & Parallelism):** Flat Python classes/structs (zero `__dict__`), 23-byte SSO strings, native `dict`/`set`, escape analysis + RAII / Perceus RC elision, and `@pyopt.parallel` / `prange` multi-core work-stealing loops.
- [ ] **Phase 5 (LLVM Release Backend & Dynamic Edge Fallback):** Optional `--features llvm` (`-O3`, ThinLTO, AVX2/NEON SIMD), `.pyopt-cache/` incremental build cache, and explicit `PyAny` fallback.
- [ ] **Phase 6 (Advanced Optimizations):** Auto-inferred read-only borrows (`&[T]`, `&str`), LLVM `noalias` loop versioning, 64-bit NaN-boxed `PyAny`, `comptime` `.rodata` evaluation, escape-gated AoS → SoA transforms, scoped bump-arena regions, and Cranelift → LLVM PGO with Deopt-to-`PyAny`.

See [`ARCHITECTURE.md`](ARCHITECTURE.md) for the full technical design and Mermaid diagrams.
