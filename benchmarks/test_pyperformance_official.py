"""Third-party production benchmark verification against `github.com/python/pyperformance`.

Imports the unmodified official reference functions from `PYOPTC_BENCH_CACHE/pyperformance`
(bm_spectral_norm, bm_scimark SOR & SparseMatMult, bm_fannkuch) and compares
CPython 3.14 vs. pyoptc v0.1.0 (Cranelift native) with exact output checks.
"""

from __future__ import annotations

import array
import importlib.util
import os
import platform
import statistics
import sys
import time
import types
from pathlib import Path

import numpy as np

BENCH_CACHE = Path(os.environ.get("PYOPTC_BENCH_CACHE", Path.home() / ".cache" / "pyoptc-benchmarks"))
PYPERF_REPO = BENCH_CACHE / "pyperformance" / "pyperformance" / "data-files" / "benchmarks"
PYOPT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PYOPT_ROOT / "python"))

import pyoptc  # noqa: E402

# Minimal stub so official pyperformance scripts import cleanly without `pip install pyperf`
_pyperf_stub = types.ModuleType("pyperf")
_pyperf_stub.perf_counter = time.perf_counter
sys.modules["pyperf"] = _pyperf_stub


def load_official_module(bench_name: str):
    path = PYPERF_REPO / bench_name / "run_benchmark.py"
    spec = importlib.util.spec_from_file_location(bench_name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ==============================================================================
# pyoptc native kernels matching the 4 official pyperformance benchmarks
# ==============================================================================

def spectral_norm_opt_src(u: list[float], v: list[float], tmp: list[float], n: int) -> float:
    for _ in range(10):
        # tmp = A * u
        for i in range(n):
            s = 0.0
            for j in range(n):
                ij = i + j
                a_ij = 1.0 / float((ij * (ij + 1)) // 2 + i + 1)
                s += a_ij * u[j]
            tmp[i] = s
        # v = At * tmp
        for i in range(n):
            s = 0.0
            for j in range(n):
                ij = j + i
                a_ji = 1.0 / float((ij * (ij + 1)) // 2 + j + 1)
                s += a_ji * tmp[j]
            v[i] = s
        # tmp = A * v
        for i in range(n):
            s = 0.0
            for j in range(n):
                ij = i + j
                a_ij = 1.0 / float((ij * (ij + 1)) // 2 + i + 1)
                s += a_ij * v[j]
            tmp[i] = s
        # u = At * tmp
        for i in range(n):
            s = 0.0
            for j in range(n):
                ij = j + i
                a_ji = 1.0 / float((ij * (ij + 1)) // 2 + j + 1)
                s += a_ji * tmp[j]
            u[i] = s

    vBv = 0.0
    vv = 0.0
    for i in range(n):
        vBv += u[i] * v[i]
        vv += v[i] * v[i]
    return vBv / vv


def sor_execute_opt_src(
    data: list[float], width: int, height: int, omega: float, cycles: int
) -> None:
    omega_q = omega * 0.25
    one_m_omega = 1.0 - omega
    for _ in range(cycles):
        for y in range(1, height - 1):
            row = y * width
            for x in range(1, width - 1):
                idx = row + x
                data[idx] = (
                    omega_q * (data[idx - width] + data[idx + width] + data[idx - 1] + data[idx + 1])
                    + one_m_omega * data[idx]
                )


def sparse_matmult_opt_src(
    m: int,
    y: list[float],
    val: list[float],
    row: list[int],
    col: list[int],
    x: list[float],
    num_iterations: int,
) -> None:
    for _ in range(num_iterations):
        for r in range(m):
            sa = 0.0
            for i in range(row[r], row[r + 1]):
                sa += x[col[i]] * val[i]
            y[r] = sa


def fannkuch_opt_src(n: int, perm: list[int], perm1: list[int], count: list[int]) -> int:
    for i in range(n):
        perm1[i] = i
        count[i] = i + 1
    max_flips = 0
    m = n - 1
    r = n

    while True:
        while r != 1:
            count[r - 1] = r
            r -= 1

        if perm1[0] != 0 and perm1[m] != m:
            for i in range(n):
                perm[i] = perm1[i]
            flips_count = 0
            k = perm[0]
            while k != 0:
                # Reverse perm[0..=k] in place
                lo = 0
                hi = k
                while lo < hi:
                    t = perm[lo]
                    perm[lo] = perm[hi]
                    perm[hi] = t
                    lo += 1
                    hi -= 1
                flips_count += 1
                k = perm[0]
            if flips_count > max_flips:
                max_flips = flips_count

        done = True
        while r != n:
            first = perm1[0]
            for i in range(r):
                perm1[i] = perm1[i + 1]
            perm1[r] = first
            count[r] -= 1
            if count[r] > 0:
                done = False
                break
            r += 1
        if done:
            return max_flips


# Compile all 4 kernels via pyoptc Cranelift
t0 = time.perf_counter()
spectral_norm_opt = pyoptc.compile(spectral_norm_opt_src)
sor_execute_opt = pyoptc.compile(sor_execute_opt_src)
sparse_matmult_opt = pyoptc.compile(sparse_matmult_opt_src)
fannkuch_opt = pyoptc.compile(fannkuch_opt_src)
compile_ms = (time.perf_counter() - t0) * 1000.0


def main() -> None:
    print(f"Repo:    github.com/python/pyperformance (official CPython benchmark suite)")
    print(f"Host:    {platform.system()} {platform.machine()} | {platform.python_implementation()} {platform.python_version()}")
    print(f"Compile: 4 official benchmark kernels compiled in {compile_ms:.2f} ms\n")

    rows: list[tuple[str, float, float, str]] = []

    # ---- 1. Official bm_spectral_norm (N=130) ----
    mod_sn = load_official_module("bm_spectral_norm")
    N = mod_sn.DEFAULT_N

    def run_sn_py():
        u = [1.0] * N
        for _ in range(10):
            v = mod_sn.eval_AtA_times_u(u)
            u = mod_sn.eval_AtA_times_u(v)
        vBv = sum(ue * ve for ue, ve in zip(u, v))
        vv = sum(ve * ve for ve in v)
        return vBv / vv

    u_np = np.ones(N, dtype=np.float64)
    v_np = np.zeros(N, dtype=np.float64)
    tmp_np = np.zeros(N, dtype=np.float64)

    res_py = run_sn_py()
    u_np.fill(1.0)
    res_opt = spectral_norm_opt(u_np, v_np, tmp_np, N)
    assert abs(res_py - res_opt) < 1e-12, f"spectral_norm mismatch: {res_py} vs {res_opt}"

    s_py, s_opt = [], []
    for _ in range(3):
        t = time.perf_counter(); run_sn_py(); s_py.append(time.perf_counter() - t)
    for _ in range(5):
        u_np.fill(1.0)
        t = time.perf_counter(); spectral_norm_opt(u_np, v_np, tmp_np, N); s_opt.append(time.perf_counter() - t)
    rows.append((f"pyperf: bm_spectral_norm (N={N})", statistics.median(s_py), statistics.median(s_opt), f"exact ({res_opt:.6f})"))

    # ---- 2. Official bm_scimark SOR (100x100, 100 cycles) ----
    mod_sci = load_official_module("bm_scimark")
    G_N, CYCLES = 100, 100
    rng = np.random.default_rng(1)
    init_grid = rng.random(G_N * G_N).astype(np.float64)

    G_py = mod_sci.Array2D(G_N, G_N)
    G_py.data = array.array("d", init_grid.tolist())
    t = time.perf_counter()
    mod_sci.SOR_execute(1.25, G_py, CYCLES, mod_sci.Array2D)
    t_py = time.perf_counter() - t

    G_opt = init_grid.copy()
    sor_execute_opt(G_opt, G_N, G_N, 1.25, CYCLES)  # warm-up
    s_opt = []
    for _ in range(5):
        G_opt = init_grid.copy()
        t = time.perf_counter()
        sor_execute_opt(G_opt, G_N, G_N, 1.25, CYCLES)
        s_opt.append(time.perf_counter() - t)

    max_err = float(np.max(np.abs(np.array(G_py.data) - G_opt)))
    assert max_err < 1e-12, f"SOR mismatch: {max_err}"
    rows.append((f"pyperf: bm_scimark SOR ({G_N}x{G_N}x{CYCLES})", t_py, statistics.median(s_opt), f"max_err={max_err:.1e}"))

    # ---- 3. Official bm_scimark SparseMatMult (N=1000, nz=5000, 1000 iters) ----
    SM_N, SM_NZ, SM_ITERS = 1000, 5000, 1000
    nr = SM_NZ // SM_N
    anz = nr * SM_N
    x_np = rng.random(SM_N).astype(np.float64)
    val_np = rng.random(anz).astype(np.float64)
    col_np = np.zeros(SM_NZ, dtype=np.int64)
    row_np = np.zeros(SM_N + 1, dtype=np.int64)
    for r in range(SM_N):
        rowr = int(row_np[r])
        step = max(1, r // nr)
        row_np[r + 1] = rowr + nr
        for i in range(nr):
            col_np[rowr + i] = (i * step) % SM_N

    y_py = array.array("d", [0.0]) * SM_N
    t_py = mod_sci.SparseCompRow_matmult(
        SM_N,
        y_py,
        array.array("d", val_np.tolist()),
        array.array("i", row_np.tolist()),
        array.array("i", col_np.tolist()),
        array.array("d", x_np.tolist()),
        SM_ITERS,
    )

    y_opt = np.zeros(SM_N, dtype=np.float64)
    sparse_matmult_opt(SM_N, y_opt, val_np, row_np, col_np, x_np, SM_ITERS)  # warm-up
    s_opt = []
    for _ in range(5):
        y_opt.fill(0.0)
        t = time.perf_counter()
        sparse_matmult_opt(SM_N, y_opt, val_np, row_np, col_np, x_np, SM_ITERS)
        s_opt.append(time.perf_counter() - t)

    max_err = float(np.max(np.abs(np.array(y_py) - y_opt)))
    assert max_err < 1e-12, f"SparseMatMult mismatch: {max_err}"
    rows.append((f"pyperf: bm_scimark SparseMM ({SM_ITERS}x)", t_py, statistics.median(s_opt), f"max_err={max_err:.1e}"))

    # ---- 4. Official bm_fannkuch (n=9) ----
    mod_fk = load_official_module("bm_fannkuch")
    FK_N = mod_fk.DEFAULT_ARG

    t = time.perf_counter()
    fk_py = mod_fk.fannkuch(FK_N)
    t_py = time.perf_counter() - t

    perm = np.zeros(FK_N, dtype=np.int64)
    perm1 = np.zeros(FK_N, dtype=np.int64)
    cnt = np.zeros(FK_N, dtype=np.int64)
    fk_opt = fannkuch_opt(FK_N, perm, perm1, cnt)
    assert fk_py == fk_opt, f"fannkuch mismatch: {fk_py} vs {fk_opt}"

    s_opt = []
    for _ in range(5):
        t = time.perf_counter()
        fannkuch_opt(FK_N, perm, perm1, cnt)
        s_opt.append(time.perf_counter() - t)
    rows.append((f"pyperf: bm_fannkuch (n={FK_N})", t_py, statistics.median(s_opt), f"exact (flips={fk_opt})"))

    # ---- Print Results ----
    print(f"{'Official pyperformance Benchmark':<38} {'CPython':>10} {'pyoptc':>11} {'Speedup':>9}  {'Verification'}")
    print("-" * 92)
    speedups = []
    for name, tp, to, ver in rows:
        sp = tp / to
        speedups.append(sp)
        print(f"{name:<38} {tp*1000:>7.2f} ms {to*1000:>8.2f} ms {sp:>8.1f}x  {ver}")
    geomean = statistics.geometric_mean(speedups)
    print("-" * 92)
    print(f"Geometric mean speedup across 4 official python/pyperformance benchmarks: {geomean:.1f}x")


if __name__ == "__main__":
    main()
