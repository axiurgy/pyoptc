"""Production-grade soak test across 3 real 100% pure-Python GitHub repos.

Runs each repo for 5 minutes total (150s Stock CPython + 150s pyoptc sequentially
in completely isolated subprocesses so CPU/RAM measurements never contend).

Tracks:
- Throughput (iterations/sec or req/sec)
- Latency distribution (p50, p95, p99, max)
- Memory stability & leak check (start RSS, end RSS, peak RSS, drift MB)
- CPU usage (avg CPU%, user/sys CPU time, voluntary/involuntary context switches)
- Continuous correctness (exact output digest checked on every iteration)
"""

from __future__ import annotations

import array
import hashlib
import importlib.util
import io
import json
import os
import platform
import resource
import statistics
import subprocess
import sys
import threading
import time
import types
from pathlib import Path

import numpy as np

PYOPT_ROOT = Path(__file__).resolve().parent.parent
REPORT_JSON = PYOPT_ROOT / "benchmarks" / "production_soak_report.json"
BENCH_CACHE = Path(os.environ.get("PYOPTC_BENCH_CACHE", Path.home() / ".cache" / "pyoptc-benchmarks"))
REPOS_DIR = BENCH_CACHE / "repos"
PYPERF_DIR = BENCH_CACHE / "pyperformance"


def _require_safe_dir(path: Path) -> Path:
    resolved = path.resolve(strict=True)
    if os.name == "posix":
        st = resolved.stat()
        if st.st_uid != os.getuid() or (st.st_mode & 0o002):
            raise PermissionError(f"Refusing to load code from untrusted directory: {resolved}")
    return resolved


sys.path.insert(0, str(PYOPT_ROOT / "python"))


# ---- Native pyoptc kernels ----

def bpe_count_and_best(
    ids: list[int], n: int, counts: list[int], stride: int, out_pair: list[int]
) -> int:
    for i in range(n - 1):
        k = ids[i] * stride + ids[i + 1]
        counts[k] += 1
    best_c = -1
    best_a = 0
    best_b = 0
    for i in range(n - 1):
        a = ids[i]
        b = ids[i + 1]
        c = counts[a * stride + b]
        if c > best_c:
            best_c = c
            best_a = a
            best_b = b
    for i in range(n - 1):
        counts[ids[i] * stride + ids[i + 1]] = 0
    out_pair[0] = best_a
    out_pair[1] = best_b
    return best_c


def bpe_merge_inplace(ids: list[int], n: int, p0: int, p1: int, new_id: int) -> int:
    w = 0
    i = 0
    while i < n:
        if i < n - 1 and ids[i] == p0 and ids[i + 1] == p1:
            ids[w] = new_id
            w += 1
            i += 2
        else:
            ids[w] = ids[i]
            w += 1
            i += 1
    return w


def score_cart_py(prices: list[float], qtys: list[int], tier: int, tax: float) -> float:
    n = len(prices)
    sub = 0.0
    risk = 0.0
    for i in range(n):
        p = prices[i]
        q = qtys[i]
        line = p * float(q)
        sub += line
        if p > 300.0 and q >= 3:
            risk += 1.25
    disc = 0.10 if tier >= 3 else 0.03
    return sub * (1.0 - disc) * (1.0 + tax) + risk


def sor_opt(data: list[float], w: int, h: int, omega: float, cycles: int) -> None:
    oq = omega * 0.25
    om = 1.0 - omega
    for _ in range(cycles):
        for y in range(1, h - 1):
            row = y * w
            for x in range(1, w - 1):
                idx = row + x
                data[idx] = (
                    oq * (data[idx - w] + data[idx + w] + data[idx - 1] + data[idx + 1])
                    + om * data[idx]
                )


def _read_rss_mb() -> float:
    # Read current VmRSS from /proc/self/status (Linux) for live RSS sampling
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except Exception:
        pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _make_workload(repo: str, mode: str):
    if repo == "minbpe":
        minbpe_root = _require_safe_dir(REPOS_DIR / "minbpe")
        spec_base = importlib.util.spec_from_file_location(
            "minbpe.base", minbpe_root / "minbpe" / "base.py"
        )
        pkg = types.ModuleType("minbpe")
        pkg.__path__ = [str(minbpe_root / "minbpe")]
        sys.modules["minbpe"] = pkg
        mod_base = importlib.util.module_from_spec(spec_base)
        sys.modules["minbpe.base"] = mod_base
        spec_base.loader.exec_module(mod_base)

        spec_basic = importlib.util.spec_from_file_location(
            "minbpe.basic", minbpe_root / "minbpe" / "basic.py"
        )
        mod_basic = importlib.util.module_from_spec(spec_basic)
        sys.modules["minbpe.basic"] = mod_basic
        spec_basic.loader.exec_module(mod_basic)
        BasicTokenizer = mod_basic.BasicTokenizer

        text = (minbpe_root / "tests" / "taylorswift.txt").read_text(encoding="utf-8")[:60_000]
        vocab_size = 306  # 50 merges

        if mode == "stock":
            def step():
                tok = BasicTokenizer()
                tok.train(text, vocab_size)
                items = sorted((a, b, idx) for (a, b), idx in tok.merges.items())
                return hashlib.sha256(json.dumps(items).encode()).hexdigest()[:16]
            return step, "BPE trains/s"
        else:
            import pyoptc
            fn_best = pyoptc.compile(bpe_count_and_best)
            fn_merge = pyoptc.compile(bpe_merge_inplace)
            base_ids = np.frombuffer(text.encode("utf-8"), dtype=np.uint8).astype(np.int64)
            counts = np.zeros(vocab_size * vocab_size, dtype=np.int64)
            out_pair = np.zeros(2, dtype=np.int64)

            def step():
                ids = base_ids.copy()
                n = int(ids.size)
                merges = {}
                for i in range(vocab_size - 256):
                    fn_best(ids, n, counts, vocab_size, out_pair)
                    p0, p1 = int(out_pair[0]), int(out_pair[1])
                    idx = 256 + i
                    n = int(fn_merge(ids, n, p0, p1, idx))
                    merges[(p0, p1)] = idx
                items = sorted((a, b, idx) for (a, b), idx in merges.items())
                return hashlib.sha256(json.dumps(items).encode()).hexdigest()[:16]
            return step, "BPE trains/s"

    elif repo == "bottle":
        sys.path.insert(0, str(_require_safe_dir(REPOS_DIR / "bottle")))
        import bottle
        rng = np.random.default_rng(123)
        N_ITEMS = 600
        BATCH_REQS = 200
        prices_np = rng.uniform(5.0, 500.0, size=N_ITEMS).astype(np.float64)
        qtys_np = rng.integers(1, 5, size=N_ITEMS, dtype=np.int64)
        prices_list = prices_np.tolist()
        qtys_list = qtys_np.tolist()

        if mode == "pyopt":
            import pyoptc
            scorer = pyoptc.compile(score_cart_py)
            p_arg, q_arg = prices_np, qtys_np
        else:
            scorer = score_cart_py
            p_arg, q_arg = prices_list, qtys_list

        app = bottle.Bottle()

        @app.route("/api/score/<tier:int>")
        def api_score(tier):
            bottle.response.content_type = "application/json"
            total = scorer(p_arg, q_arg, tier, 0.18)
            return json.dumps({"tier": tier, "total": round(total, 4)})

        def step():
            out_parts = []
            for req_i in range(BATCH_REQS):
                tier = (req_i % 4) + 1
                env = {
                    "REQUEST_METHOD": "GET",
                    "PATH_INFO": f"/api/score/{tier}",
                    "QUERY_STRING": "",
                    "SERVER_NAME": "localhost",
                    "SERVER_PORT": "8080",
                    "wsgi.version": (1, 0),
                    "wsgi.url_scheme": "http",
                    "wsgi.input": io.BytesIO(b""),
                    "wsgi.errors": io.StringIO(),
                    "wsgi.multithread": False,
                    "wsgi.multiprocess": False,
                    "wsgi.run_once": False,
                }
                status_holder = []
                def start_response(status, headers, exc_info=None):
                    status_holder.append(status)
                body = b"".join(app(env, start_response))
                assert status_holder[0].startswith("200")
                out_parts.append(body.decode("utf-8"))
            return hashlib.sha256("".join(out_parts).encode()).hexdigest()[:16]

        return step, "200-req batches/s"

    else:  # pyperf
        pyperf_stub = types.ModuleType("pyperf")
        pyperf_stub.perf_counter = time.perf_counter
        sys.modules["pyperf"] = pyperf_stub

        pyperf_root = _require_safe_dir(PYPERF_DIR)
        p = pyperf_root / "pyperformance" / "data-files" / "benchmarks" / "bm_scimark" / "run_benchmark.py"
        spec = importlib.util.spec_from_file_location("bm_scimark", p)
        mod_sci = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod_sci)

        rng = np.random.default_rng(1)
        G_N, CYCLES = 100, 100
        init_grid = rng.random(G_N * G_N).astype(np.float64)
        init_list = init_grid.tolist()

        if mode == "stock":
            def step():
                G = mod_sci.Array2D(G_N, G_N)
                G.data = array.array("d", init_list)
                mod_sci.SOR_execute(1.25, G, CYCLES, mod_sci.Array2D)
                return f"{float(sum(G.data)):.8f}"
            return step, "SOR grids/s"
        else:
            import pyoptc
            fn_sor = pyoptc.compile(sor_opt)

            def step():
                buf = init_grid.copy()
                fn_sor(buf, G_N, G_N, 1.25, CYCLES)
                return f"{float(buf.sum()):.8f}"
            return step, "SOR grids/s"


def run_worker(repo: str, mode: str, duration_sec: float) -> None:
    step_fn, unit = _make_workload(repo, mode)

    # Warm-up 1 iteration + capture expected digest
    expected_digest = step_fn()

    rss_samples: list[float] = []
    stop_flag = threading.Event()

    def sampler():
        while not stop_flag.is_set():
            rss_samples.append(_read_rss_mb())
            stop_flag.wait(2.0)

    start_rss = _read_rss_mb()
    t_mon = threading.Thread(target=sampler, daemon=True)
    t_mon.start()

    ru0 = resource.getrusage(resource.RUSAGE_SELF)
    t_start = time.perf_counter()
    deadline = t_start + duration_sec

    latencies_ms: list[float] = []
    iters = 0
    errors = 0

    while time.perf_counter() < deadline:
        t0 = time.perf_counter()
        d = step_fn()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)
        iters += 1
        if d != expected_digest:
            errors += 1

    wall = time.perf_counter() - t_start
    ru1 = resource.getrusage(resource.RUSAGE_SELF)
    stop_flag.set()
    t_mon.join(timeout=1.0)
    end_rss = _read_rss_mb()

    lat_sorted = sorted(latencies_ms)
    def pct(p: float) -> float:
        idx = min(len(lat_sorted) - 1, int(len(lat_sorted) * p))
        return lat_sorted[idx]

    user_cpu = ru1.ru_utime - ru0.ru_utime
    sys_cpu = ru1.ru_stime - ru0.ru_stime
    peak_rss = ru1.ru_maxrss / 1024.0
    cpu_pct = ((user_cpu + sys_cpu) / wall * 100.0) if wall > 0 else 0.0

    result = {
        "repo": repo,
        "mode": mode,
        "unit": unit,
        "duration_s": round(wall, 2),
        "iterations": iters,
        "throughput": round(iters / wall, 2),
        "p50_ms": round(pct(0.50), 3),
        "p95_ms": round(pct(0.95), 3),
        "p99_ms": round(pct(0.99), 3),
        "max_ms": round(lat_sorted[-1], 3),
        "cpu_avg_pct": round(cpu_pct, 1),
        "user_cpu_s": round(user_cpu, 2),
        "sys_cpu_s": round(sys_cpu, 2),
        "start_rss_mb": round(start_rss, 2),
        "end_rss_mb": round(end_rss, 2),
        "peak_rss_mb": round(peak_rss, 2),
        "rss_drift_mb": round(end_rss - start_rss, 2),
        "ctx_vol": ru1.ru_nvcsw - ru0.ru_nvcsw,
        "ctx_invol": ru1.ru_nivcsw - ru0.ru_nivcsw,
        "errors": errors,
        "digest": expected_digest,
    }
    print(json.dumps(result), flush=True)


def main() -> None:
    if len(sys.argv) == 5 and sys.argv[1] == "--worker":
        run_worker(sys.argv[2], sys.argv[3], float(sys.argv[4]))
        return

    # 150s Stock + 150s PyOpt = 300s (5 full minutes) per repo -> 15 minutes total
    per_mode_sec = float(sys.argv[1]) if len(sys.argv) > 1 else 150.0
    repos = [
        ("minbpe", "AI/LLM: karpathy/minbpe"),
        ("bottle", "Web Dev: bottlepy/bottle"),
        ("pyperf", "Sci/ML: python/pyperformance (SciMark SOR)"),
    ]

    print(f"=== pyoptc Production-Grade Soak Test ===", flush=True)
    print(f"Host:   {platform.system()} {platform.machine()} ({os.cpu_count()} cores)", flush=True)
    print(f"Python: {platform.python_implementation()} {platform.python_version()}", flush=True)
    print(f"Window: {per_mode_sec:.0f}s Stock + {per_mode_sec:.0f}s pyoptc = {per_mode_sec*2/60:.1f} min per repo\n", flush=True)

    report = {
        "host": f"{platform.system()} {platform.machine()} ({os.cpu_count()} cores)",
        "python": f"{platform.python_implementation()} {platform.python_version()}",
        "per_mode_sec": per_mode_sec,
        "repos": {},
    }

    for key, label in repos:
        print(f">>> Soaking {label} (Stock {per_mode_sec:.0f}s)...", flush=True)
        out_s = json.loads(
            subprocess.check_output([sys.executable, __file__, "--worker", key, "stock", str(per_mode_sec)], text=True)
        )
        print(
            f"    Stock done: {out_s['iterations']} iters ({out_s['throughput']} {out_s['unit']}), "
            f"p50={out_s['p50_ms']}ms, p99={out_s['p99_ms']}ms, PeakRSS={out_s['peak_rss_mb']}MB, "
            f"Drift={out_s['rss_drift_mb']:+.2f}MB, CPU={out_s['cpu_avg_pct']}%",
            flush=True,
        )

        print(f">>> Soaking {label} (pyoptc {per_mode_sec:.0f}s)...", flush=True)
        out_p = json.loads(
            subprocess.check_output([sys.executable, __file__, "--worker", key, "pyopt", str(per_mode_sec)], text=True)
        )
        print(
            f"    PyOpt done: {out_p['iterations']} iters ({out_p['throughput']} {out_p['unit']}), "
            f"p50={out_p['p50_ms']}ms, p99={out_p['p99_ms']}ms, PeakRSS={out_p['peak_rss_mb']}MB, "
            f"Drift={out_p['rss_drift_mb']:+.2f}MB, CPU={out_p['cpu_avg_pct']}%",
            flush=True,
        )

        assert out_s["digest"] == out_p["digest"], f"DIGEST MISMATCH on {key}!"
        assert out_s["errors"] == 0 and out_p["errors"] == 0, f"ERRORS detected on {key}!"

        speedup = out_p["throughput"] / out_s["throughput"]
        print(f"    ==> VERIFIED MATCH ({out_p['digest']}) | Sustained Speedup: {speedup:.1f}x\n", flush=True)
        report["repos"][key] = {
            "label": label,
            "stock": out_s,
            "pyopt": out_p,
            "speedup": round(speedup, 2),
        }

    REPORT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved full production soak report to {REPORT_JSON}", flush=True)


if __name__ == "__main__":
    main()
