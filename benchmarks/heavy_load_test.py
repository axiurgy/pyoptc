"""Heavy real-world stress tests: AI/ML + Web (Django/Flask-style repeated & multi-threaded requests).

Compares standard CPython 3.14 vs. pyoptc (Cranelift native, zero-copy NumPy buffers,
GIL-free multi-threading via ctypes.CFUNCTYPE).
"""

from __future__ import annotations

import concurrent.futures
import os
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))

import pyoptc  # noqa: E402


# ==============================================================================
# 1. AI / ML WORKLOADS
# ==============================================================================

def matmul_f64_py(
    a: list[float], b: list[float], out: list[float], m: int, k: int, n: int
) -> None:
    """Dense matrix multiply C[m x n] = A[m x k] @ B[k x n] (linear layer / attention)."""
    for i in range(m):
        row_a = i * k
        row_c = i * n
        for j in range(n):
            acc = 0.0
            for p in range(k):
                acc += a[row_a + p] * b[p * n + j]
            out[row_c + j] = acc


def rag_top1_search_py(
    query: list[float], docs: list[float], num_docs: int, dim: int
) -> int:
    """RAG / Vector-DB nearest-neighbor search (cosine similarity with Newton sqrt)."""
    q_norm_sq = 0.0
    for d in range(dim):
        qv = query[d]
        q_norm_sq += qv * qv

    best_idx = 0
    best_score = -1e30

    for doc_i in range(num_docs):
        base = doc_i * dim
        dot = 0.0
        d_norm_sq = 0.0
        for d in range(dim):
            dv = docs[base + d]
            dot += query[d] * dv
            d_norm_sq += dv * dv

        denom_sq = q_norm_sq * d_norm_sq
        if denom_sq > 0.0:
            # 6-iteration Newton-Raphson sqrt (compiled natively)
            x = denom_sq
            if x > 1.0:
                x = x * 0.5
            for _ in range(8):
                x = 0.5 * (x + denom_sq / x)
            score = dot / x
        else:
            score = 0.0

        if score > best_score:
            best_score = score
            best_idx = doc_i

    return best_idx


def relu_scale_clip_py(weights: list[float], scale: float, max_val: float) -> float:
    """In-place neural net activation pass (ReLU + scale + clip) returning checksum."""
    n = len(weights)
    checksum = 0.0
    for i in range(n):
        v = weights[i]
        if v < 0.0:
            v = 0.0
        v = v * scale
        if v > max_val:
            v = max_val
        weights[i] = v
        checksum += v
    return checksum


# ==============================================================================
# 2. WEB BACKEND (DJANGO / FLASK STYLE REPEATED REQUEST LOAD)
# ==============================================================================

def web_request_order_score_py(
    prices: list[float],
    qtys: list[int],
    user_tier: int,
    coupon_pct: float,
    tax_rate: float,
) -> float:
    """Simulates a heavy Django/Flask checkout + fraud-risk + dynamic pricing handler."""
    n = len(prices)
    subtotal = 0.0
    total_items = 0
    risk_score = 0.0

    for i in range(n):
        p = prices[i]
        q = qtys[i]
        line = p * float(q)
        subtotal += line
        total_items += q
        if p > 250.0 and q >= 3:
            risk_score += 1.5
        elif line > 500.0:
            risk_score += 0.75

    # Tiered loyalty discount
    discount = coupon_pct
    if user_tier >= 3:
        discount += 0.08
    elif user_tier == 2:
        discount += 0.04
    if total_items >= 20:
        discount += 0.03
    if discount > 0.35:
        discount = 0.35

    net = subtotal * (1.0 - discount)
    tax = net * tax_rate
    # Fold risk penalty into final audit total
    return net + tax + (risk_score * 0.01)


def web_batch_requests_py(
    prices: list[float], qtys: list[int], num_requests: int
) -> float:
    """Simulates handling `num_requests` repeated API requests back-to-back."""
    n = len(prices)
    acc = 0.0
    for req in range(num_requests):
        tier = (req % 4) + 1
        coupon = 0.05 if (req % 3 == 0) else 0.0
        subtotal = 0.0
        items = 0
        for i in range(n):
            q = qtys[i]
            subtotal += prices[i] * float(q)
            items += q
        disc = coupon + (0.08 if tier >= 3 else 0.02)
        if items >= 20:
            disc += 0.03
        acc += subtotal * (1.0 - disc) * 1.18
    return acc


# Compile all heavy workloads natively via Cranelift
t_compile0 = time.perf_counter()
matmul_f64_opt = pyoptc.compile(matmul_f64_py)
rag_top1_search_opt = pyoptc.compile(rag_top1_search_py)
relu_scale_clip_opt = pyoptc.compile(relu_scale_clip_py)
web_request_order_score_opt = pyoptc.compile(web_request_order_score_py)
web_batch_requests_opt = pyoptc.compile(web_batch_requests_py)
compile_ms = (time.perf_counter() - t_compile0) * 1000.0


def measure_median(fn, *args, repeats: int = 3) -> tuple[float, object]:
    out = fn(*args)  # warm-up
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn(*args)
        samples.append(time.perf_counter() - t0)
    return statistics.median(samples), out


def main() -> None:
    print(f"OS:      {platform.system()} {platform.machine()} ({os.cpu_count()} CPU cores)")
    print(f"Python:  {platform.python_implementation()} {platform.python_version()}")
    print(f"Compile: All 5 heavy functions JIT-compiled in {compile_ms:.2f} ms\n")

    results: list[tuple[str, float, float, str]] = []

    # --- 1. AI/ML: Dense MatMul (160 x 160 = 4.1M FMAs) ---
    rng = np.random.default_rng(42)
    M, K, N = 160, 160, 160
    a_np = rng.standard_normal(M * K).astype(np.float64)
    b_np = rng.standard_normal(K * N).astype(np.float64)
    c_py_list = [0.0] * (M * N)
    c_opt_np = np.zeros(M * N, dtype=np.float64)

    a_list = a_np.tolist()
    b_list = b_np.tolist()

    t_py, _ = measure_median(matmul_f64_py, a_list, b_list, c_py_list, M, K, N, repeats=2)
    t_opt, _ = measure_median(matmul_f64_opt, a_np, b_np, c_opt_np, M, K, N, repeats=5)
    max_diff = float(np.max(np.abs(np.array(c_py_list) - c_opt_np)))
    assert max_diff < 1e-9, f"MatMul mismatch: {max_diff}"
    results.append((f"AI/ML: MatMul ({M}x{K} @ {K}x{N})", t_py, t_opt, f"max_err={max_diff:.1e}"))

    # --- 2. AI/ML: RAG Vector Search (8,000 docs x 128 dims = 1.024M floats) ---
    NUM_DOCS, DIM = 8_000, 128
    q_np = rng.standard_normal(DIM).astype(np.float64)
    docs_np = rng.standard_normal(NUM_DOCS * DIM).astype(np.float64)
    q_list = q_np.tolist()
    docs_list = docs_np.tolist()

    t_py, idx_py = measure_median(rag_top1_search_py, q_list, docs_list, NUM_DOCS, DIM, repeats=2)
    t_opt, idx_opt = measure_median(rag_top1_search_opt, q_np, docs_np, NUM_DOCS, DIM, repeats=5)
    assert idx_py == idx_opt, f"RAG top-1 mismatch: {idx_py} vs {idx_opt}"
    results.append((f"AI/ML: RAG Search ({NUM_DOCS:,}x{DIM}d)", t_py, t_opt, f"top1={idx_opt} (exact)"))

    # --- 3. AI/ML: ReLU + Scale + Clip (2,000,000 float64 in-place) ---
    W_N = 2_000_000
    w_base = rng.standard_normal(W_N).astype(np.float64)
    w_py = w_base.tolist()
    w_opt = w_base.copy()

    t0 = time.perf_counter()
    chk_py = relu_scale_clip_py(w_py, 1.5, 2.0)
    t_py = time.perf_counter() - t0

    t0 = time.perf_counter()
    chk_opt = relu_scale_clip_opt(w_opt, 1.5, 2.0)
    t_opt = time.perf_counter() - t0
    assert abs(chk_py - chk_opt) / max(1.0, abs(chk_py)) < 1e-11
    results.append((f"AI/ML: ReLU+Clip ({W_N:,} f64)", t_py, t_opt, "exact match"))

    # --- 4. Web (Django/Flask): 10,000 Repeated Checkout/Risk Requests (50-item cart) ---
    CART_N = 50
    NUM_REQS = 10_000
    prices_np = rng.uniform(5.0, 400.0, size=CART_N).astype(np.float64)
    qtys_np = rng.integers(1, 6, size=CART_N, dtype=np.int64)
    prices_list = prices_np.tolist()
    qtys_list = qtys_np.tolist()

    # Also verify single-request handler parity
    r1 = web_request_order_score_py(prices_list, qtys_list, 3, 0.05, 0.18)
    r2 = web_request_order_score_opt(prices_np, qtys_np, 3, 0.05, 0.18)
    assert abs(r1 - r2) < 1e-9

    t_py, tot_py = measure_median(web_batch_requests_py, prices_list, qtys_list, NUM_REQS, repeats=3)
    t_opt, tot_opt = measure_median(web_batch_requests_opt, prices_np, qtys_np, NUM_REQS, repeats=5)
    assert abs(tot_py - tot_opt) / abs(tot_py) < 1e-11
    rps_py = NUM_REQS / t_py
    rps_opt = NUM_REQS / t_opt
    results.append((
        f"Web: {NUM_REQS:,} API Requests (50 items)",
        t_py,
        t_opt,
        f"{rps_py:,.0f} -> {rps_opt:,.0f} req/s",
    ))

    # --- 5. Web Multi-Core Concurrency (4 Threads - GIL Blocked vs. GIL Released) ---
    THREADS = 4
    REQS_PER_THREAD = 10_000

    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=THREADS) as ex:
        futs = [
            ex.submit(web_batch_requests_py, prices_list, qtys_list, REQS_PER_THREAD)
            for _ in range(THREADS)
        ]
        py_mt_res = [f.result() for f in futs]
    t_py_mt = time.perf_counter() - t0

    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=THREADS) as ex:
        futs = [
            ex.submit(web_batch_requests_opt, prices_np, qtys_np, REQS_PER_THREAD)
            for _ in range(THREADS)
        ]
        opt_mt_res = [f.result() for f in futs]
    t_opt_mt = time.perf_counter() - t0

    for a, b in zip(py_mt_res, opt_mt_res):
        assert abs(a - b) / abs(a) < 1e-11

    total_mt_reqs = THREADS * REQS_PER_THREAD
    results.append((
        f"Web: {THREADS}-Thread Load ({total_mt_reqs:,} reqs)",
        t_py_mt,
        t_opt_mt,
        f"GIL-free ({total_mt_reqs / t_opt_mt:,.0f} req/s)",
    ))

    # --- Print Summary Table ---
    print(f"{'Heavy Workload':<36} {'CPython':>10} {'pyoptc':>11} {'Speedup':>9}  {'Details'}")
    print("-" * 96)
    for name, tp, to, detail in results:
        speedup = tp / to if to > 0 else float("inf")
        print(f"{name:<36} {tp*1000:>7.2f} ms {to*1000:>8.2f} ms {speedup:>8.1f}x  {detail}")

    # --- 6. Data Memory Footprint Comparison (2M floats) ---
    # Deep size of Python list[float] (list pointer array + 2M 24-byte PyFloatObject)
    py_list_bytes = sys.getsizeof(w_py) + len(w_py) * sys.getsizeof(1.5)
    opt_buf_bytes = w_opt.nbytes
    print("\n== Memory Footprint (2,000,000 float64 weights) ==")
    print(f"  CPython list[float]:       {py_list_bytes / (1024*1024):6.2f} MB")
    print(f"  pyoptc flat f64 buf:   {opt_buf_bytes / (1024*1024):6.2f} MB  ({py_list_bytes / opt_buf_bytes:.2f}x less RAM)")


if __name__ == "__main__":
    main()
