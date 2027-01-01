# pyoptc Roadmap

This roadmap turns the project vision into staged releases. Dates are intentionally omitted; a milestone is complete when its acceptance criteria are met, not when a calendar date arrives.

## v0.1 — Developer Preview

The current release is an experimental JIT for a narrow, explicitly typed subset of Python. It supports native scalar types, selected homogeneous buffers, control flow, recursion, and a C ABI bridge. It does not preserve all Python integer semantics: compiled integer arithmetic can wrap at signed 64-bit boundaries. Performance measurements currently cover selected kernels and are not direct comparisons against other Python compilers.

## v0.2 — Trust and Correctness

**Goal:** Make compilation behavior understandable and prevent unsupported semantics from being mistaken for ordinary Python behavior.

- Add `mode="strict"` and `mode="fast"` to the compile API. Strict mode rejects operations whose semantics cannot be preserved. Fast mode permits only explicitly documented deviations.
- Remove silent integer wraparound from strict mode. Preserve Python arbitrary-precision results through promotion, or reject compilation when that guarantee cannot be provided. Raising `OverflowError` on an otherwise valid Python integer operation is not equivalent to Python semantics.
- Improve source diagnostics for unsupported constructs and semantic restrictions.
- Add compiler metadata and `pyoptc.explain(compiled_function)` for status, backend, selected types, optimization decisions, semantic guarantees, and failure or fallback reasons.
- Make auto-mode compile/fallback decisions observable. Do not silently imply that a function was accelerated.
- Add automated integer-overflow differential tests, strict-mode semantic tests, and fast-mode tests that pin each documented deviation.
- Add automated tests for compilation status, fallback reasons, and inferred-type diagnostics.
- Run the supported Python-version matrix in CI for the Python API and FFI bridge, in addition to the existing cross-OS native tests.

**Release gate:** v0.2 is not complete when APIs merely exist. The automated tests above must pass in CI on every supported Python version and operating system; differential cases must compare against CPython, including values around `2**63` and `-(2**63)`. A user can determine whether a function compiled and what guarantees apply. Strict mode never silently wraps a Python integer operation or substitutes a different exception for a valid Python result. Unsupported behavior fails with a useful diagnostic.

## v0.3 — Performance and Evidence

**Goal:** Establish repeatable evidence for where pyoptc helps and improve the supported numerical interface.

- Publish reproducible scripts and raw results for CPython, pyoptc, Cython, and Numba on the same workloads and machine configuration.
- Separate cold startup, compile time, first call, warm execution, and end-to-end measurements.
- Include correctness checks, memory measurements, and multithreaded cases where each tool supports a comparable setup.
- Expand NumPy interoperability based on concrete user workloads and explicit dtype, layout, and mutation contracts.
- Add compilation and runtime profiling output.
- Add a benchmark regression process that records environment details and does not treat a noisy timing change as a correctness failure.

**Acceptance:** Every published comparison can be reproduced from repository scripts, reports raw measurements and environment metadata, and compares equivalent algorithms and outputs.

## v0.4 — Native Deployment

**Goal:** Reduce runtime JIT costs and make deployment artifacts predictable.

- Add ahead-of-time artifact generation for supported targets.
- Add a versioned, target-aware compilation cache with invalidation tests.
- Improve platform wheel coverage and installation diagnostics.
- Expand the supported Python subset only when semantics and diagnostics are specified and tested.
- Document deployment compatibility, artifact portability, and rebuild requirements.

**Acceptance:** A user can build, install, and run a supported compiled artifact without relying on undocumented local build state; cached output is invalidated when relevant inputs change.

## Later work

Potential areas include richer Python objects, classes, strings and dictionaries, broader exception support, and additional backends. These are exploratory until a concrete use case, semantic contract, and implementation plan are established. They are not v0.2–v0.4 commitments.

See [`VISION.md`](VISION.md) for project principles and [`COMPETITIVE_ANALYSIS.md`](COMPETITIVE_ANALYSIS.md) for the current landscape.
