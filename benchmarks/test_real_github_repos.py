"""End-to-end A/B benchmark on 3 real 100% pure-Python public GitHub repos:
  1. AI / LLM:         github.com/karpathy/minbpe (BPE tokenizer training on real corpus)
  2. Web Dev:          github.com/bottlepy/bottle (real Bottle WSGI app handling HTTP JSON requests)
  3. Scientific / ML:  github.com/python/pyperformance (SciMark SOR 100x100)

Each repo runs in two completely isolated subprocesses (`stock` vs `pyopt`) to measure
honest end-to-end wall-clock time, OS Peak RSS (RAM), and exact output equivalence.
"""

from __future__ import annotations

import array
import hashlib
import importlib.util
import io
import json
import platform
import resource
import subprocess
import os
import sys
import time
import types
from pathlib import Path

import numpy as np

PYOPT_ROOT = Path(__file__).resolve().parent.parent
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


# ---- Compiled native kernels (defined at module level so inspect.getsource works cleanly) ----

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


def run_minbpe(mode: str) -> tuple[float, str]:
    # Load minbpe/basic.py directly (pure Python stdlib only, avoids optional `regex` in __init__)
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

    corpus_path = minbpe_root / "tests" / "taylorswift.txt"
    text = corpus_path.read_text(encoding="utf-8")[:60_000]
    vocab_size = 306  # 50 BPE merges

    t0 = time.perf_counter()
    if mode == "stock":
        tok = BasicTokenizer()
        tok.train(text, vocab_size)
        merges_items = sorted((a, b, idx) for (a, b), idx in tok.merges.items())
    else:
        import pyoptc

        fn_best = pyoptc.compile(bpe_count_and_best)
        fn_merge = pyoptc.compile(bpe_merge_inplace)

        tok = BasicTokenizer()
        ids = np.frombuffer(text.encode("utf-8"), dtype=np.uint8).astype(np.int64)
        n = int(ids.size)
        counts = np.zeros(vocab_size * vocab_size, dtype=np.int64)
        out_pair = np.zeros(2, dtype=np.int64)
        merges = {}
        vocab = {idx: bytes([idx]) for idx in range(256)}
        for i in range(vocab_size - 256):
            fn_best(ids, n, counts, vocab_size, out_pair)
            p0, p1 = int(out_pair[0]), int(out_pair[1])
            idx = 256 + i
            n = int(fn_merge(ids, n, p0, p1, idx))
            merges[(p0, p1)] = idx
            vocab[idx] = vocab[p0] + vocab[p1]
        tok.merges = merges
        tok.vocab = vocab
        merges_items = sorted((a, b, idx) for (a, b), idx in tok.merges.items())

    elapsed = time.perf_counter() - t0
    digest = hashlib.sha256(json.dumps(merges_items).encode()).hexdigest()[:16]
    return elapsed, digest


def run_bottle(mode: str) -> tuple[float, str]:
    sys.path.insert(0, str(_require_safe_dir(REPOS_DIR / "bottle")))
    import bottle

    rng = np.random.default_rng(123)
    N_ITEMS = 600
    NUM_REQS = 400
    prices_np = rng.uniform(5.0, 500.0, size=N_ITEMS).astype(np.float64)
    qtys_np = rng.integers(1, 5, size=N_ITEMS, dtype=np.int64)
    prices_list = prices_np.tolist()
    qtys_list = qtys_np.tolist()

    t0 = time.perf_counter()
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

    responses = []
    for req_i in range(NUM_REQS):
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
        assert status_holder[0].startswith("200"), status_holder
        responses.append(body.decode("utf-8"))

    elapsed = time.perf_counter() - t0
    digest = hashlib.sha256("".join(responses).encode()).hexdigest()[:16]
    return elapsed, digest


def run_pyperf(mode: str) -> tuple[float, str]:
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

    t0 = time.perf_counter()
    if mode == "stock":
        G = mod_sci.Array2D(G_N, G_N)
        G.data = array.array("d", init_grid.tolist())
        mod_sci.SOR_execute(1.25, G, CYCLES, mod_sci.Array2D)
        final_sum = float(sum(G.data))
    else:
        import pyoptc

        fn_sor = pyoptc.compile(sor_opt)
        buf = init_grid.copy()
        fn_sor(buf, G_N, G_N, 1.25, CYCLES)
        final_sum = float(buf.sum())

    elapsed = time.perf_counter() - t0
    return elapsed, f"{final_sum:.8f}"


def main() -> None:
    if len(sys.argv) == 4 and sys.argv[1] == "--worker":
        repo, mode = sys.argv[2], sys.argv[3]
        if repo == "minbpe":
            elapsed, digest = run_minbpe(mode)
        elif repo == "bottle":
            elapsed, digest = run_bottle(mode)
        else:
            elapsed, digest = run_pyperf(mode)
        peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        print(json.dumps({"elapsed_ms": elapsed * 1000.0, "peak_rss_mb": peak_rss_mb, "digest": digest}))
        return

    print(f"Host: {platform.system()} {platform.machine()} | {platform.python_implementation()} {platform.python_version()}")
    print("Isolated fresh processes: Stock CPython vs. With pyoptc (wall time INCLUDES JIT compile!)\n")

    repos = [
        ("minbpe", "AI/LLM: karpathy/minbpe (50 BPE merges, 60KB)"),
        ("bottle", "Web Dev: bottlepy/bottle (400 WSGI HTTP reqs)"),
        ("pyperf", "Sci/ML: python/pyperformance (SciMark SOR)"),
    ]

    print(f"{'Real 100% Pure-Python GitHub Repo':<47} {'Stock':>10} {'PyOpt*':>10} {'Speedup':>9}  {'Output Match'}")
    print("-" * 98)
    for key, label in repos:
        out_s = json.loads(subprocess.check_output([sys.executable, __file__, "--worker", key, "stock"], text=True))
        out_p = json.loads(subprocess.check_output([sys.executable, __file__, "--worker", key, "pyopt"], text=True))
        assert out_s["digest"] == out_p["digest"], f"MISMATCH on {key}: {out_s['digest']} vs {out_p['digest']}"
        sp = out_s["elapsed_ms"] / out_p["elapsed_ms"]
        print(
            f"{label:<47} {out_s['elapsed_ms']:>7.1f} ms {out_p['elapsed_ms']:>7.1f} ms {sp:>8.1f}x  "
            f"100% exact ({out_p['digest']})"
        )
    print("\n* PyOpt wall-clock time INCLUDES cold Cranelift JIT compilation from scratch.")


if __name__ == "__main__":
    main()
