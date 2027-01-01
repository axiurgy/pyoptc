# Security Policy

## Scope
pyoptc compiles a static subset of Python into native CPU machine code via Rust and Cranelift and loads it across a C ABI boundary (`ctypes.CFUNCTYPE`). Security-sensitive boundaries include:
- **Buffer bounds & pointer safety** across the Python ↔ Native FFI boundary.
- **JIT code-memory permissions** (W^X enforcement in `cranelift-jit`).
- **Integer overflow, division-by-zero, and malformed Python AST inputs** in `pyoptc-compiler`.

## Reporting a Vulnerability
Please **do not** open a public GitHub issue for security vulnerabilities (memory corruption, out-of-bounds reads/writes, arbitrary code execution via crafted ASTs, or FFI safety bugs).

Instead, report privately via **GitHub Security Advisories** ("Report a vulnerability" in the repository's Security tab) with:
1. A minimal Python reproducer triggering the bug.
2. OS, CPU architecture, Rust version, and Python version.
3. Expected vs. observed behavior (including crash trace or sanitizer output if available).

We aim to acknowledge reports within 72 hours and coordinate a fix before public disclosure.
