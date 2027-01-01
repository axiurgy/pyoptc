# User Examples & Before vs. After Benchmark (`test/`)

Run these examples to see how `pyoptc` works on single-file kernels and multi-file projects, and compare execution **without `pyoptc`** vs. **with `pyoptc`**.

## 1. Before vs. After Benchmark (`compare_before_after.py`)
Runs pure CPython vs. `@pyoptc.compile` side by side on 3 workloads (integer loop, `array.array` float64 dot product, and recursive `fib`), verifying identical outputs:

```bash
PYTHONPATH=python python3 test/compare_before_after.py
```
*(If installed via `pip install pyoptc`, run `python3 test/compare_before_after.py` directly.)*

## 2. Zero-Edit Multi-File Project (`multi_file_app/`)
Neither `main.py` nor `kernels.py` imports `pyoptc`. Compare running with and without `pyoptc`:

```bash
# Without pyoptc (stock CPython):
python3 test/multi_file_app/main.py

# With pyoptc zero-edit runner (compiles main.py + imported kernels.py):
PYTHONPATH=python python3 -m pyoptc test/multi_file_app/main.py

# With opt-in startup hook (compiles imported kernels.py):
PYTHONPATH=python PYOPTC_AUTO=1 python3 test/multi_file_app/main.py
```
