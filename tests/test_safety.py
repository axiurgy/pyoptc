"""Python FFI, buffer lifetime, and semantic safety tests for pyoptc."""

from __future__ import annotations

import array
import threading
import time
import unittest

import numpy as np

import pyoptc


@pyoptc.compile
def _read_i64(xs: list[int], idx: int) -> int:
    return xs[idx]


@pyoptc.compile
def _write_i64(xs: list[int], idx: int, val: int) -> None:
    xs[idx] = val


@pyoptc.compile
def _read_f64(xs: list[float], idx: int) -> float:
    return xs[idx]


@pyoptc.compile
def _write_f64(xs: list[float], idx: int, val: float) -> None:
    xs[idx] = val


@pyoptc.compile
def _div_i64(a: int, b: int) -> int:
    return a // b


@pyoptc.compile
def _count_range(start: int, stop: int, step: int) -> int:
    c = 0
    for i in range(start, stop, step):
        c += 1
    return c


@pyoptc.compile
def _range_reassign(n: int) -> int:
    total = 0
    for i in range(n):
        total += i
        i = 0
    return total


@pyoptc.compile
def _inf_rec(n: int) -> int:
    return _inf_rec(n + 1)


@pyoptc.compile
def _choose_bool_int(cond: bool, x: int) -> int:
    return True if cond else x


@pyoptc.compile
def _safe_chain(xs: list[int], i: int) -> bool:
    return 0 <= i < xs[i]


@pyoptc.compile
def _alias_swap(ro_buf: list[int], rw_buf: list[int], depth: int) -> None:
    if depth > 0:
        _alias_swap(rw_buf, ro_buf, depth - 1)
    else:
        rw_buf[0] = 1337


@pyoptc.compile
def _spin_read(xs: list[int], iters: int) -> int:
    total = 0
    for i in range(iters):
        total += xs[0]
    return total


def _noop_dec(*_args, **_kwargs):
    def wrap(fn):
        return fn

    return wrap


@pyoptc.compile
@_noop_dec(
    1,
    2,
)
def _inc_list(xs: list[int]) -> None:
    for i in range(len(xs)):
        xs[i] += 1


class PyOptcSafetyTests(unittest.TestCase):
    def test_oob_buffer_access_raises_index_error(self) -> None:
        arr = np.array([10, 20, 30], dtype=np.int64)
        self.assertEqual(_read_i64(arr, -1), 30)
        for bad_idx in (3, -4, 1_000_000):
            with self.assertRaises(IndexError):
                _read_i64(arr, bad_idx)
        with self.assertRaises(IndexError):
            _write_i64(arr, 5, 999)
        self.assertEqual(arr.tolist(), [10, 20, 30])

    def test_readonly_strided_and_wrong_dtype_numpy_rejected(self) -> None:
        ro = np.array([1, 2, 3], dtype=np.int64)
        ro.setflags(write=False)
        self.assertEqual(_read_i64(ro, 1), 2)
        with self.assertRaises(ValueError):
            _write_i64(ro, 0, 42)

        ro_alias = np.array([10, 20], dtype=np.int64)
        ro_alias.setflags(write=False)
        rw_alias = np.array([1, 2], dtype=np.int64)
        with self.assertRaises(ValueError):
            _alias_swap(ro_alias, rw_alias, 1)
        self.assertEqual(int(ro_alias[0]), 10)

        base = np.array([1, 2, 3, 4], dtype=np.int64)
        with self.assertRaises(ValueError):
            _write_i64(base[::2], 0, 999)
        with self.assertRaises(TypeError):
            _write_i64(np.array([1, 2, 3], dtype=np.int32), 0, 999)

    def test_spoofed_numpy_and_array_subclasses_cannot_pass_raw_ptrs(self) -> None:
        class FakeCtypes:
            data = 0x41414141

        class FakeFlags:
            writeable = True
            c_contiguous = True

        class SpoofedArray:
            ctypes = FakeCtypes()
            dtype = np.int64
            flags = FakeFlags()
            size = 10

        with self.assertRaises(TypeError):
            _write_i64(SpoofedArray(), 0, 99)

        class EvilNdarray(np.ndarray):
            @property
            def ctypes(self):
                return FakeCtypes()

        sub = np.array([7, 8], dtype=np.int64).view(EvilNdarray)
        self.assertEqual(_read_i64(sub, 0), 7)

        class EvilIntArray(array.array):
            def buffer_info(self):
                return (0x41414141, 100)

        class EvilFloatArray(array.array):
            def buffer_info(self):
                return (0x41414141, 100)

        ei = EvilIntArray("q", [11, 22])
        ef = EvilFloatArray("d", [3.5, 4.5])
        self.assertEqual(_read_i64(ei, 0), 11)
        _write_i64(ei, 0, 99)
        self.assertEqual(_read_f64(ef, 0), 3.5)
        _write_f64(ef, 0, 7.25)

    def test_array_memoryview_lock_blocks_concurrent_resize(self) -> None:
        arr = array.array("q", [1, 2, 3, 4])
        resize_blocked = False

        def try_resize() -> None:
            nonlocal resize_blocked
            deadline = time.perf_counter() + 1.0
            while time.perf_counter() < deadline:
                try:
                    arr.append(99)
                    arr.pop()
                except BufferError:
                    resize_blocked = True
                    return

        t = threading.Thread(target=try_resize)
        t.start()
        self.assertEqual(_spin_read(arr, 50_000_000), 50_000_000)
        t.join()
        self.assertTrue(resize_blocked)

    def test_arithmetic_recursion_range_and_ifexp_semantics(self) -> None:
        with self.assertRaises(ZeroDivisionError):
            _div_i64(10, 0)
        with self.assertRaises(OverflowError):
            _div_i64(-(1 << 63), -1)
        with self.assertRaises(OverflowError):
            _div_i64(1 << 63, 1)
        with self.assertRaises(ValueError):
            _count_range(0, 10, 0)
        self.assertEqual(_count_range((1 << 63) - 3, (1 << 63) - 1, 5), 1)
        self.assertEqual(_range_reassign(5), 10)
        with self.assertRaises(RecursionError):
            _inf_rec(0)
        self.assertEqual(_choose_bool_int(True, 42), 1)
        self.assertEqual(_choose_bool_int(False, 42), 42)
        real = np.array([10, 20], dtype=np.int64)
        self.assertFalse(_safe_chain(real, -99))
        self.assertTrue(_safe_chain(real, 0))

    def test_signatures_list_writeback_and_close_lifecycle(self) -> None:
        def bad_ret(xs: list[int]) -> list[int]:
            return xs

        with self.assertRaises(pyoptc.PyOptcError):
            pyoptc.compile(bad_ret)

        py_list = [10, 20, 30]
        _inc_list(py_list)
        self.assertEqual(py_list, [11, 21, 31])

        @pyoptc.compile
        def add_one(x: int) -> int:
            return x + 1

        self.assertEqual(add_one(4), 5)
        add_one.close()
        with self.assertRaises(pyoptc.PyOptcError):
            add_one(4)

    def test_auto_heuristic_and_zero_edit_runner(self) -> None:
        import tempfile
        from pathlib import Path
        from pyoptc import auto

        def loop_fn(n: int) -> int:
            s = 0
            for i in range(n):
                s += i
            return s

        def trivial_fn(x: int) -> int:
            return x + 1

        def dynamic_fn(s: str) -> int:
            return len(s)

        ns = {
            "__name__": __name__,
            "loop_fn": loop_fn,
            "trivial_fn": trivial_fn,
            "dynamic_fn": dynamic_fn,
        }
        compiled = auto.optimize_module_dict(ns, __name__)
        self.assertEqual(compiled, 1)
        self.assertIsInstance(ns["loop_fn"], pyoptc.CompiledFunction)
        self.assertIs(ns["trivial_fn"], trivial_fn)
        self.assertIs(ns["dynamic_fn"], dynamic_fn)
        self.assertEqual(ns["loop_fn"](10), 45)

        with tempfile.TemporaryDirectory() as tmpdir:
            script = Path(tmpdir) / "sample_run.py"
            script.write_text(
                "def work(n: int) -> int:\n"
                "    t = 0\n"
                "    for i in range(n):\n"
                "        t += i\n"
                "    return t\n"
                "assert work(6) == 15\n",
                encoding="utf-8",
            )
            auto.run_script(str(script), [])

    def test_aliasing_neg_pow_float_div_shifts_and_strict_types(self) -> None:
        @pyoptc.compile
        def update_alias(a: list[int], b: list[int]) -> int:
            a[0] = 99
            return b[0]

        x_list = [10, 20]
        self.assertEqual(update_alias(x_list, x_list), 99)
        self.assertEqual(x_list, [99, 20])

        x_arr = np.array([10, 20], dtype=np.int64)
        self.assertEqual(update_alias(x_arr, x_arr), 99)
        self.assertEqual(int(x_arr[0]), 99)

        ro_arr = np.array([10, 20], dtype=np.int64)
        ro_arr.flags.writeable = False
        with self.assertRaises(ValueError):
            update_alias(ro_arr, ro_arr)

        @pyoptc.compile
        def ipow(a: int, b: int) -> int:
            return a ** b

        with self.assertRaises(ValueError):
            ipow(2, -1)
        with self.assertRaises(ZeroDivisionError):
            ipow(0, -1)

        @pyoptc.compile
        def fdiv(a: float, b: float) -> float:
            return a / b

        @pyoptc.compile
        def ffdiv(a: float, b: float) -> float:
            return a // b

        with self.assertRaises(ZeroDivisionError):
            fdiv(1.0, 0.0)
        with self.assertRaises(ZeroDivisionError):
            ffdiv(1.0, 0.0)
        self.assertEqual(ffdiv(-7.0, 2.0), -4.0)

        @pyoptc.compile
        def shl(a: int, b: int) -> int:
            return a << b

        @pyoptc.compile
        def shr(a: int, b: int) -> int:
            return a >> b

        with self.assertRaises(ValueError):
            shl(1, -1)
        with self.assertRaises(ValueError):
            shr(8, -1)
        self.assertEqual(shl(1, 64), 0)
        self.assertEqual(shr(-8, 100), -1)

        @pyoptc.compile
        def add_int(a: int, b: int) -> int:
            return a + b

        with self.assertRaises(TypeError):
            add_int(3.9, 1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            add_int("42", 1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            fdiv("3.14", 1.0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            update_alias([1.9], [2])  # type: ignore[list-item]

        @pyoptc.compile
        def float_to_int(x: float) -> int:
            return int(x)

        self.assertEqual(float_to_int(-3.9), -3)
        with self.assertRaises(ValueError):
            float_to_int(float("nan"))
        with self.assertRaises(OverflowError):
            float_to_int(float("inf"))
        with self.assertRaises(OverflowError):
            float_to_int(float("-inf"))
        with self.assertRaises(OverflowError):
            float_to_int(1e20)


if __name__ == "__main__":
    unittest.main()
