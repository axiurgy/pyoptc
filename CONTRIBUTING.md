# Contributing to pyoptc

pyoptc's end goal is to serve as a reliable, cross-platform **internal native compilation tool for the Python ecosystem**. Correctness, semantic fidelity, and honest measurement always come before speed claims.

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
- **Differential correctness required:** Every new Python construct or optimization pass must include differential tests proving identical outputs and edge-case semantics against CPython.
- **Honest benchmarks:** Never claim a speedup without reproducible median measurements, OS/CPU/Python version, and exact output verification.
- **Cross-OS compatibility:** Keep all C ABI and Python loader code working across Linux (`.so`), Windows (`.dll`), and macOS (`.dylib`).

## License
By contributing to pyoptc, you agree that your contributions will be licensed under the **Apache License 2.0** (see [`LICENSE`](LICENSE)).
