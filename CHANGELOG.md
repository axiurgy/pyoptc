# Changelog

All notable changes to pyoptc are documented in this file.

## [0.1.1] - 2027-01-02
### Fixed
- **Identity-Aware Buffer Aliasing:** Deduplicated buffer marshaling by `(id(arg), kind)` in `CompiledFunction.__call__`, preserving Python object-identity mutation semantics and single writeback across aliased `list` and buffer parameters.
- **Negative Integer Exponentiation:** Trapped `0 ** neg` with `ZeroDivisionError` and `base ** neg` with `ValueError` in `pyopt_pow_i64` instead of silently returning `0`.
- **Float Division & `Float -> Int` Conversions:** Added `0.0` denominator traps (`ZeroDivisionError`) for float `/` and `//`, and guarded `int(float)` conversions against `NaN` (`ValueError`) and `+/-inf` or out-of-range values (`OverflowError`).
- **Deterministic Shift Semantics:** Trapped negative shift counts (`ValueError`) and saturated shifts `>= 64` deterministically across x86_64 and ARM64.
- **Strict Input Validation & Lints:** Enforced `operator.index` and `numbers.Real` validation on scalar and list entry points (rejecting silent float/string truncation with `TypeError`), added `# Safety` FFI docs, and resolved Clippy warnings.
- **Documentation Alignment:** Reconciled `README.md` `pyperformance` figures with `benchmarks/results/pyperformance_suite_results.json` and documented v0.1 semantic boundaries.

## [0.1.0] - 2027-01-01
### Added
- **3-crate Rust workspace** (`pyoptc-rt`, `pyoptc-compiler`, `pyoptc-cli`) with pure-Rust `rustpython-parser` frontend and `cranelift-jit 0.139.1` SSA backend.
- **Cross-OS / Cross-Python-Version C ABI (`libpyoptc_compiler.so` / `.dll` / `.dylib`)** loaded via `ctypes.CFUNCTYPE` - works across Python 3.9–3.14+ without `Python.h` lock-in, automatically releasing the CPython GIL.
- **Zero-copy NumPy & `array.array` buffer support** (`list[int]` / `list[float]` lowered to contiguous `(ptr, len)`).
- **Inline branchless Python-exact `//` and `%`** in Cranelift SSA IR + trusted contiguous buffer loads.
- **`pyoptc check` & `pyoptc run` CLI** with full function-body validation and line/column diagnostics.
- **Cross-OS GitHub Actions CI** (`.github/workflows/ci.yml`) for Ubuntu, Windows, and macOS.
- **Verified benchmark & soak suites:** 8 official `python/pyperformance` kernels (90.5x geomean, publication PNG charts), 15-minute production soak on `karpathy/minbpe` (28.3x), `bottlepy/bottle` (2.09x), and `python/pyperformance` (291.8x) with 0 errors and 0 memory leaks.
