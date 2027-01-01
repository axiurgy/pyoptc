# Contributing to pyoptc

pyoptc is an experimental native compiler for explicitly typed, performance-critical Python functions. It intends to challenge established Python compilation tools over time. Correctness, transparency, and reproducible evidence come before speed claims. See [`VISION.md`](VISION.md), [`ROADMAP.md`](ROADMAP.md), and [`COMPETITIVE_ANALYSIS.md`](COMPETITIVE_ANALYSIS.md).

## Development Setup
1. Install Rust (stable) and Python 3.9+ (with `numpy` for zero-copy buffer tests).
2. Build and run all Rust unit tests:
   ```bash
   cargo test --workspace
   cargo build --release --workspace
   ```
3. Run the Python differential correctness & benchmark suite:
   ```bash
   python3 benchmarks/run_benchmarks.py
   ```

## Engineering Rules for Pull Requests
- **Zero compiler warnings:** `cargo test --workspace` and `cargo build --release --workspace` must pass cleanly.
- **Differential correctness required:** Every new Python construct or optimization pass must include automated differential tests against CPython, including relevant edge cases. A release milestone is complete only after its acceptance criteria are demonstrated by passing CI tests.
- **Integer semantics:** Never treat checked overflow as automatically Python-compatible. Python integers are arbitrary precision; strict compilation must preserve their results or reject compilation.
- **Transparent compilation:** Tests and user-facing diagnostics must distinguish compiled functions from fallback functions and explain inferred types and fallback reasons where available.
- **Honest benchmarks:** Never claim a speedup without reproducible median measurements, OS/CPU/Python version, and exact output verification.
- **Cross-OS compatibility:** Keep all C ABI and Python loader code working across Linux (`.so`), Windows (`.dll`), and macOS (`.dylib`).

## License
By contributing to pyoptc, you agree that your contributions will be licensed under the **Apache License 2.0** (see [`LICENSE`](LICENSE)).
